/**
 * 聊天窗口：多轮对话，调用 /api/conversation；展示三步进度与推荐结果。
 */
import React, { useState, useRef, useEffect } from 'react';
import MessageBubble from './MessageBubble';
import ProgressIndicator from './ProgressIndicator';
import LoadingDots from './LoadingDots';
import Button from './common/Button';
import Textarea from './common/Textarea';
import { api } from '../utils/api';
import { QUICK_HINTS } from '../utils/constants';
import type { Message } from '../App';

/** 对话 API 返回的上下文（人数、几菜几汤、忌口、偏好等） */
export interface ConversationContext {
  people_count?: number | null;
  dish_count?: number | null;
  soup_count?: number | null;
  avoid_foods?: string[];
  preferences?: string[];
  current_suggestions?: Array<{ id?: string; name?: string }>;
}

interface ChatWindowProps {
  messages: Message[];
  setMessages: React.Dispatch<React.SetStateAction<Message[]>>;
}

const ChatWindow: React.FC<ChatWindowProps> = ({ messages, setMessages }) => {
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [sessionId] = useState(() => `session-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`);
  const [step, setStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(3);
  const [context, setContext] = useState<ConversationContext>({});
  const [stepCompletion, setStepCompletion] = useState<{ step1: boolean; step2: boolean; step3: boolean }>({
    step1: false,
    step2: false,
    step3: false,
  });
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // 自动聚焦输入框
  const inputRef = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (!loading && inputRef.current) {
      inputRef.current.focus();
    }
  }, [loading]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;

    const userMessage = input.trim();
    setInput('');

    const userMsg: Message = {
      id: messages.length + 1,
      content: userMessage,
      isUser: true
    };
    setMessages(prev => [...prev, userMsg]);
    setLoading(true);

    try {
      const response = await api.conversation.send(sessionId, userMessage);

      setStep(response.step ?? 0);
      setTotalSteps(response.total_steps ?? 3);
      if (response.context) {
        setContext(response.context);
      }
      if (response.step_completion) {
        setStepCompletion(response.step_completion);
      }

      const aiMsg: Message = {
        id: messages.length + 2,
        content: response.response ?? '',
        isUser: false
      };
      setMessages(prev => [...prev, aiMsg]);
    } catch (error) {
      console.error('发送消息失败:', error);
      const errorMsg: Message = {
        id: messages.length + 2,
        content: '抱歉，我暂时无法回答。请稍后再试。',
        isUser: false
      };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="h-full flex flex-col rounded-2xl overflow-hidden bg-[var(--bg-card)] border border-[var(--border-soft)] shadow-[var(--shadow-soft)]">
      {/* 步骤进度 + 已选条件 */}
      <ProgressIndicator
        step={step}
        totalSteps={totalSteps}
        stepCompletion={stepCompletion}
        context={context}
      />

      <div className="flex-1 overflow-y-auto p-4 md:p-5">
        <div className="space-y-4 min-h-full">
          {messages.map(msg => (
            <MessageBubble
              key={msg.id}
              message={msg.content}
              isUser={msg.isUser}
            />
          ))}
          {loading && <LoadingDots />}
          <div ref={messagesEndRef} />
        </div>
      </div>

      <div className="shrink-0 border-t border-[var(--border-soft)] p-4 bg-white/60">
        <Textarea
          ref={inputRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="告诉我你想吃什么，或直接说人数、几菜几汤…"
          className="w-full mb-2"
          rows={2}
          disabled={loading}
        />
        <div className="flex justify-between items-center gap-2">
          <div className="flex flex-wrap gap-2 flex-1">
            {QUICK_HINTS.map((hint) => (
              <button
                key={hint}
                onClick={() => setInput(hint)}
                className="px-3 py-1.5 text-sm rounded-full bg-white border border-[var(--border-soft)] text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/50 hover:border-[var(--primary-soft)]/50 transition-colors"
              >
                {hint}
              </button>
            ))}
          </div>
          <Button
            onClick={handleSend}
            disabled={loading || !input.trim()}
            className="px-5 shrink-0"
          >
            {loading ? '…' : '发送'}
          </Button>
        </div>
      </div>
    </div>
  );
};

export default ChatWindow;
