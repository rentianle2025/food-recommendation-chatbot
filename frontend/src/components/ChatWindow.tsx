/**
 * 聊天窗口：多轮对话，调用 /api/conversation；展示三步进度与推荐结果。
 */
import React, { useState, useRef, useEffect } from 'react';
import MessageBubble from './MessageBubble';
import axios from 'axios';
import type { Message } from '../App';

/** 对话 API 返回的上下文（人数、几菜几汤、忌口、偏好等） */
export interface ConversationContext {
  people_count?: number | null;
  dish_count?: number | null;
  soup_count?: number | null;
  avoid_foods?: string[];
  preferences?: string[];
  cuisine?: string | null;
  cooking_style?: string | null;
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
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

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
      const response = await axios.post('http://localhost:8000/api/conversation', {
        session_id: sessionId,
        message: userMessage
      });

      setStep(response.data.step ?? 0);
      setTotalSteps(response.data.total_steps ?? 3);
      if (response.data.context) {
        setContext(response.data.context);
      }

      const aiMsg: Message = {
        id: messages.length + 2,
        content: response.data.response ?? '',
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

  const hasContext = context.people_count != null || (context.avoid_foods && context.avoid_foods.length > 0) || (context.preferences && context.preferences.length > 0);

  return (
    <div className="h-full flex flex-col rounded-2xl overflow-hidden bg-[var(--bg-card)] border border-[var(--border-soft)] shadow-[var(--shadow-soft)]">
      {/* 步骤进度 + 已选条件 */}
      <div className="shrink-0 border-b border-[var(--border-soft)] bg-white/60 px-4 py-2.5 flex flex-col gap-2">
        <div className="flex items-center justify-between text-sm">
          <span className="text-[var(--warm-muted)]">
            步骤 <span className="font-medium text-[var(--primary)]">{step}</span> / {totalSteps}
          </span>
        </div>
        {hasContext && (
          <div className="flex flex-wrap gap-2">
            {context.people_count != null && (
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs bg-[var(--primary-light)]/50 text-[var(--warm-ink)]">
                {context.people_count} 人
              </span>
            )}
            {context.dish_count != null && (
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs bg-[var(--primary-light)]/50 text-[var(--warm-ink)]">
                {context.dish_count} 菜 {context.soup_count ? `+ ${context.soup_count} 汤` : ''}
              </span>
            )}
            {context.avoid_foods && context.avoid_foods.length > 0 && (
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs bg-amber-100/80 text-[var(--warm-ink)]">
                忌口：{context.avoid_foods.join('、')}
              </span>
            )}
            {context.preferences && context.preferences.length > 0 && (
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs bg-[var(--primary-light)]/50 text-[var(--warm-ink)]">
                偏好：{context.preferences.join('、')}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-4 md:p-5">
        <div className="space-y-4 min-h-full">
          {messages.map(msg => (
            <MessageBubble
              key={msg.id}
              message={msg.content}
              isUser={msg.isUser}
            />
          ))}
          {loading && (
            <div className="flex justify-start mb-4">
              <div className="rounded-2xl rounded-bl-md px-4 py-3 bg-amber-50/90 border border-amber-200/60">
                <div className="flex space-x-1.5">
                  <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                  <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                  <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>
      </div>

      <div className="shrink-0 border-t border-[var(--border-soft)] p-4 bg-white/60">
        <div className="flex gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder="告诉我你想吃什么，或直接说人数、几菜几汤…"
            className="flex-1 rounded-xl border border-[var(--border-soft)] bg-white px-4 py-3 focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 resize-none placeholder:text-amber-800/50 text-[var(--warm-ink)]"
            rows={2}
            disabled={loading}
          />
          <button
            onClick={handleSend}
            disabled={loading || !input.trim()}
            className="bg-[var(--primary)] text-white px-5 rounded-xl font-medium hover:opacity-95 disabled:opacity-50 disabled:cursor-not-allowed transition-opacity shadow-sm"
          >
            {loading ? '…' : '发送'}
          </button>
        </div>
        <div className="mt-2.5 flex flex-wrap gap-2 justify-center">
          {['推荐川菜', '简单家常菜', '辣的食物', '清淡的晚餐'].map((hint) => (
            <button
              key={hint}
              onClick={() => setInput(hint)}
              className="text-sm text-[var(--warm-muted)] hover:text-[var(--primary)] hover:bg-[var(--primary-light)]/40 px-3 py-1.5 rounded-full transition-colors"
            >
              {hint}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};

export default ChatWindow;
