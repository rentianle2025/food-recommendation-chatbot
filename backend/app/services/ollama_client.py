"""
Ollama 客户端封装：使用 Ollama 原生 API 调用本地 Ollama。
"""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from ..core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """消息对象"""
    role: str
    content: str


@dataclass
class Choice:
    """选择对象（兼容 OpenAI 格式）"""
    message: Message
    index: int = 0
    finish_reason: str = "stop"


@dataclass
class ChatCompletionResponse:
    """聊天补全响应（兼容 OpenAI 格式）"""
    choices: List[Choice]
    model: str
    usage: Optional[Dict[str, int]] = None

    def __post_init__(self):
        if self.usage is None:
            self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class OllamaClient:
    """Ollama 客户端，使用原生 API 进行 chat completion。"""

    def __init__(self) -> None:
        # 使用 Ollama 原生 API 地址（不是 /v1 兼容接口）
        base_url = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434/v1")
        # 将 /v1 替换为原生 API 路径
        if base_url.endswith("/v1"):
            base_url = base_url.replace("/v1", "")
        self.api_base_url = base_url.rstrip("/")
        self.model = getattr(settings, "DEFAULT_MODEL", "qwen2.5:7b")
        self.timeout = 60  # 增加超时时间到 60 秒，给模型加载更多时间
        
        # 创建 requests session，配置连接池和重试策略
        self.session = requests.Session()
        
        # 配置重试策略（仅对连接错误重试，不对 HTTP 错误重试）
        retry_strategy = Retry(
            total=0,  # 禁用 urllib3 的自动重试，我们自己处理
            backoff_factor=0,
            status_forcelist=[],
        )
        
        # 创建 HTTPAdapter，禁用连接池复用（每次使用新连接）
        adapter = HTTPAdapter(
            pool_connections=1,
            pool_maxsize=1,
            max_retries=retry_strategy,
            pool_block=False,
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # 设置默认请求头
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "food-chatbot/1.0",
        })
        
        logger.info("Ollama 客户端已初始化（原生 API），模型: %s，地址: %s", self.model, self.api_base_url)
        
        # 启动时检查连接
        self._health_check()

    def _health_check(self) -> None:
        """启动时检查 Ollama 服务是否可用（带重试机制）"""
        health_check_url = f"{self.api_base_url}/api/tags"
        max_attempts = 3
        wait_between_attempts = 2  # 秒
        
        for attempt in range(max_attempts):
            try:
                # 每次创建新的请求，避免连接复用问题
                # 使用 session，但明确关闭连接
                resp = self.session.get(
                    health_check_url, 
                    timeout=5,
                    headers={"Connection": "close"},  # 明确关闭连接
                    allow_redirects=True,
                )
                if resp.status_code == 200:
                    try:
                        models = resp.json().get("models", [])
                        model_names = [m.get("name") for m in models]
                        if self.model in model_names:
                            logger.info("✅ Ollama 服务正常，模型 %s 已安装", self.model)
                        else:
                            logger.warning("⚠️  模型 %s 未找到，可用模型: %s", self.model, model_names)
                        return  # 成功，退出
                    except Exception as json_err:
                        full_error = (
                            f"健康检查响应 JSON 解析失败\n"
                            f"请求 URL: {health_check_url}\n"
                            f"响应状态码: {resp.status_code}\n"
                            f"响应头: {dict(resp.headers)}\n"
                            f"响应内容: {resp.text}\n"
                            f"JSON 解析错误: {str(json_err)}"
                        )
                        logger.warning("⚠️  健康检查响应解析失败:\n%s", full_error)
                        return  # 即使解析失败也不重试
                elif resp.status_code == 502:
                    # 502 可能是暂时的（模型加载中），重试
                    if attempt < max_attempts - 1:
                        full_error = (
                            f"健康检查收到 502（可能是模型加载中）\n"
                            f"请求 URL: {health_check_url}\n"
                            f"响应状态码: {resp.status_code}\n"
                            f"响应头: {dict(resp.headers)}\n"
                            f"响应内容: {resp.text}\n"
                            f"响应内容长度: {len(resp.text)} 字符\n"
                            f"尝试 {attempt + 1}/{max_attempts}，等待 {wait_between_attempts} 秒后重试..."
                        )
                        logger.debug("⚠️  %s", full_error)
                        time.sleep(wait_between_attempts)
                        continue
                    else:
                        # 最后一次尝试也失败
                        full_error = (
                            f"健康检查失败（尝试 {max_attempts} 次后仍收到 502）\n"
                            f"请求 URL: {health_check_url}\n"
                            f"响应状态码: {resp.status_code}\n"
                            f"响应头: {dict(resp.headers)}\n"
                            f"响应内容: {resp.text}\n"
                            f"响应内容长度: {len(resp.text)} 字符\n"
                            f"提示: 这可能是暂时的，Ollama 可能正在加载模型。首次 API 调用时会自动重试。"
                        )
                        logger.warning("⚠️  Ollama 服务响应异常:\n%s", full_error)
                        return  # 不再重试
                else:
                    # 其他 HTTP 错误
                    full_error = (
                        f"健康检查失败\n"
                        f"请求 URL: {health_check_url}\n"
                        f"响应状态码: {resp.status_code}\n"
                        f"响应头: {dict(resp.headers)}\n"
                        f"响应内容: {resp.text}\n"
                        f"响应内容长度: {len(resp.text)} 字符"
                    )
                    logger.warning("⚠️  Ollama 服务响应异常:\n%s", full_error)
                    return  # 其他错误不重试
            except requests.exceptions.Timeout as e:
                if attempt < max_attempts - 1:
                    logger.debug("⚠️  健康检查超时（尝试 %d/%d），等待 %d 秒后重试...", 
                               attempt + 1, max_attempts, wait_between_attempts)
                    time.sleep(wait_between_attempts)
                    continue
                else:
                    full_error = (
                        f"健康检查超时（尝试 {max_attempts} 次）\n"
                        f"请求 URL: {health_check_url}\n"
                        f"超时设置: 5 秒\n"
                        f"异常类型: {type(e).__name__}\n"
                        f"异常信息: {str(e)}\n"
                        f"完整堆栈: {repr(e)}\n"
                        f"提示: 应用启动后首次调用可能需要加载模型"
                    )
                    logger.warning("⚠️  健康检查超时:\n%s", full_error)
                    return
            except requests.exceptions.ConnectionError as e:
                if attempt < max_attempts - 1:
                    logger.debug("⚠️  健康检查连接错误（尝试 %d/%d），等待 %d 秒后重试...", 
                               attempt + 1, max_attempts, wait_between_attempts)
                    time.sleep(wait_between_attempts)
                    continue
                else:
                    full_error = (
                        f"健康检查连接错误（尝试 {max_attempts} 次）\n"
                        f"请求 URL: {health_check_url}\n"
                        f"异常类型: {type(e).__name__}\n"
                        f"异常信息: {str(e)}\n"
                        f"完整堆栈: {repr(e)}\n"
                        f"提示: 请确认 ollama serve 正在运行"
                    )
                    logger.warning("⚠️  无法连接到 Ollama 服务:\n%s", full_error)
                    return
            except Exception as e:
                full_error = (
                    f"健康检查未知异常\n"
                    f"请求 URL: {health_check_url}\n"
                    f"异常类型: {type(e).__name__}\n"
                    f"异常信息: {str(e)}\n"
                    f"完整堆栈: {repr(e)}\n"
                    f"提示: 应用启动后首次调用可能需要加载模型"
                )
                logger.warning("⚠️  健康检查失败:\n%s", full_error)
                return  # 未知异常不重试

    def _convert_messages_to_ollama_format(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        将 OpenAI 格式的消息转换为 Ollama 格式
        Ollama 原生 API 使用 role/content 格式，与 OpenAI 兼容
        """
        ollama_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Ollama 支持 system/user/assistant
            if role in ["system", "user", "assistant"]:
                ollama_messages.append({"role": role, "content": content})
            else:
                # 其他角色默认转为 user
                ollama_messages.append({"role": "user", "content": content})
        return ollama_messages

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False
    ) -> ChatCompletionResponse:
        """
        聊天补全（使用 Ollama 原生 API）
        
        Args:
            messages: 消息列表，格式 [{"role": "user", "content": "..."}]
            temperature: 温度参数（0.0-1.0）
            max_tokens: 最大token数
            stream: 是否流式输出（暂不支持）
            
        Returns:
            ChatCompletionResponse: 兼容 OpenAI 格式的响应对象
            
        Raises:
            Exception: Ollama 服务不可用或模型未加载
        """
        if stream:
            raise NotImplementedError("流式输出暂未实现，请使用 stream=False")
        
        # 转换消息格式
        ollama_messages = self._convert_messages_to_ollama_format(messages)
        
        # 构建请求参数
        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
        }
        
        # 设置可选参数（统一在 options 中处理）
        payload["options"] = {}
        
        # 设置 temperature
        if temperature is not None:
            payload["options"]["temperature"] = temperature
        else:
            # 使用默认值
            default_temp = getattr(settings, "DEFAULT_TEMPERATURE", 0.7)
            payload["options"]["temperature"] = default_temp
        
        # 设置 max_tokens（Ollama 使用 num_predict）
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        
        # 重试机制：最多尝试 2 次，首次遇到 502 时等待后重试
        max_attempts = 2
        last_exception = None
        request_url = f"{self.api_base_url}/api/chat"  # 提前定义，确保异常处理中可以访问
        
        for attempt in range(max_attempts):
            try:
                # 记录请求详情
                logger.debug("Ollama API 请求 (尝试 %d/%d): URL=%s, model=%s, payload=%s", 
                           attempt + 1, max_attempts, request_url, self.model, payload)
                
                # 调用 Ollama 原生 API，使用 session 并明确关闭连接
                resp = self.session.post(
                    request_url,
                    json=payload,
                    timeout=self.timeout,
                    headers={"Connection": "close"}  # 明确关闭连接，避免连接复用问题
                )
                
                # 检查 HTTP 状态码
                if resp.status_code == 200:
                    try:
                        result = resp.json()
                    except Exception as json_err:
                        logger.error("响应解析 JSON 失败: %s，原始响应: %s", str(json_err), resp.text)
                        raise Exception(f"响应 JSON 解析失败: {json_err}, 原始响应: {resp.text}")
                    
                    # 提取回复内容
                    message_content = result.get("message", {}).get("content", "")
                    
                    # 构建兼容 OpenAI 格式的响应
                    response = ChatCompletionResponse(
                        choices=[
                            Choice(
                                message=Message(
                                    role="assistant",
                                    content=message_content
                                )
                            )
                        ],
                        model=self.model,
                        usage=result.get("eval_count", {}),  # Ollama 可能返回 token 统计
                    )
                    
                    logger.debug("Ollama API 调用成功，模型: %s", self.model)
                    return response
                    
                elif resp.status_code == 502:
                    # 502 Bad Gateway：通常是模型正在加载
                    full_error = (
                        f"HTTP 502 Bad Gateway\n"
                        f"请求 URL: {request_url}\n"
                        f"请求 payload: {payload}\n"
                        f"响应状态码: {resp.status_code}\n"
                        f"响应头: {dict(resp.headers)}\n"
                        f"响应内容: {resp.text}\n"
                        f"响应内容长度: {len(resp.text)} 字符"
                    )
                    
                    if attempt < max_attempts - 1:
                        wait_time = 5  # 等待 5 秒
                        logger.warning("Ollama 返回 502（可能是模型加载中），等待 %d 秒后重试...\n完整错误信息:\n%s", 
                                     wait_time, full_error)
                        time.sleep(wait_time)
                        continue
                    else:
                        error_msg = f"Ollama 返回 502 Bad Gateway（尝试 {max_attempts} 次后仍失败）\n完整错误信息:\n{full_error}"
                        logger.error(error_msg)
                        raise Exception(error_msg)
                else:
                    full_error = (
                        f"HTTP {resp.status_code}\n"
                        f"请求 URL: {request_url}\n"
                        f"请求 payload: {payload}\n"
                        f"响应状态码: {resp.status_code}\n"
                        f"响应头: {dict(resp.headers)}\n"
                        f"响应内容: {resp.text}\n"
                        f"响应内容长度: {len(resp.text)} 字符"
                    )
                    error_msg = f"Ollama API 返回错误\n完整错误信息:\n{full_error}"
                    logger.error(error_msg)
                    raise Exception(error_msg)
                    
            except requests.exceptions.Timeout as e:
                full_error = (
                    f"请求超时异常\n"
                    f"请求 URL: {request_url}\n"
                    f"请求 payload: {payload}\n"
                    f"超时设置: {self.timeout} 秒\n"
                    f"异常类型: {type(e).__name__}\n"
                    f"异常信息: {str(e)}\n"
                    f"完整堆栈: {repr(e)}"
                )
                error_msg = f"请求超时（{self.timeout}秒），模型可能正在加载或响应过慢\n完整错误信息:\n{full_error}"
                logger.exception("请求超时异常")
                logger.error(error_msg)
                raise Exception(error_msg) from e
            except requests.exceptions.ConnectionError as e:
                full_error = (
                    f"连接错误\n"
                    f"请求 URL: {request_url}\n"
                    f"请求 payload: {payload}\n"
                    f"异常类型: {type(e).__name__}\n"
                    f"异常信息: {str(e)}\n"
                    f"完整堆栈: {repr(e)}"
                )
                error_msg = f"无法连接到 Ollama 服务 (地址: {self.api_base_url})，请确认服务已启动\n完整错误信息:\n{full_error}"
                logger.exception("连接错误")
                logger.error(error_msg)
                raise Exception(error_msg) from e
            except requests.exceptions.RequestException as e:
                # 其他 requests 异常
                full_error = (
                    f"请求异常\n"
                    f"请求 URL: {request_url}\n"
                    f"请求 payload: {payload}\n"
                    f"异常类型: {type(e).__name__}\n"
                    f"异常信息: {str(e)}\n"
                    f"完整堆栈: {repr(e)}"
                )
                last_exception = e
                err_msg = str(e)
                
                # 如果是 502 且还有重试机会
                if "502" in err_msg and attempt < max_attempts - 1:
                    wait_time = 5
                    logger.warning("遇到 502 错误，等待 %d 秒后重试...\n完整错误信息:\n%s", wait_time, full_error)
                    time.sleep(wait_time)
                    continue
                
                # 其他错误直接抛出
                error_msg = f"Ollama API 调用失败\n完整错误信息:\n{full_error}"
                logger.exception("请求异常")
                logger.error(error_msg)
                raise Exception(error_msg) from e
            except Exception as e:
                # 其他所有异常
                full_error = (
                    f"未知异常\n"
                    f"请求 URL: {request_url}\n"
                    f"请求 payload: {payload}\n"
                    f"异常类型: {type(e).__name__}\n"
                    f"异常信息: {str(e)}\n"
                    f"完整堆栈: {repr(e)}"
                )
                last_exception = e
                err_msg = str(e)
                
                # 如果是 502 且还有重试机会
                if "502" in err_msg and attempt < max_attempts - 1:
                    wait_time = 5
                    logger.warning("遇到 502 错误，等待 %d 秒后重试...\n完整错误信息:\n%s", wait_time, full_error)
                    time.sleep(wait_time)
                    continue
                
                # 其他错误直接抛出
                error_msg = f"Ollama API 调用失败\n完整错误信息:\n{full_error}"
                logger.exception("未知异常")
                logger.error(error_msg)
                raise Exception(error_msg) from e
        
        # 所有重试都失败
        if last_exception:
            raise last_exception
        raise Exception("未知错误：所有重试均失败")
