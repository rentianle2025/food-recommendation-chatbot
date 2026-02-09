import React from 'react';
import ReactMarkdown from 'react-markdown';

interface MessageBubbleProps {
  message: string;
  isUser: boolean;
}

const MessageBubble: React.FC<MessageBubbleProps> = ({ message, isUser }) => {
  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4`}>
      <div
        className={`max-w-[75%] rounded-2xl px-4 py-3 ${
          isUser
            ? 'bg-[var(--primary)] text-white rounded-br-md'
            : 'bg-white/95 text-[var(--warm-ink)] border border-[var(--border-soft)] rounded-bl-md shadow-sm'
        }`}
      >
        <div className={`whitespace-pre-wrap break-words text-[15px] ${!isUser ? '[&_strong]:font-bold [&_p]:my-0.5 markdown-content' : ''}`}>
          {isUser ? (
            message
          ) : (
            <ReactMarkdown>{message}</ReactMarkdown>
          )}
        </div>
      </div>
    </div>
  );
};

export default MessageBubble;
