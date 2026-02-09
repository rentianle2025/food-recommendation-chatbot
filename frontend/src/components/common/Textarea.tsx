/**
 * 通用文本域组件
 */
import React from 'react';

interface TextareaProps extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
  error?: string;
}

const Textarea = React.forwardRef<HTMLTextAreaElement, TextareaProps>(
  ({ label, error, className = '', ...props }, ref) => {
    return (
      <div>
        {label && (
          <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
            {label}
          </label>
        )}
        <textarea
          ref={ref}
          className={`w-full border border-[var(--border-soft)] rounded-xl px-4 py-3 bg-white text-[var(--warm-ink)] placeholder:text-amber-800/50 focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 resize-none ${error ? 'border-red-300' : ''} ${className}`}
          {...props}
        />
        {error && (
          <p className="mt-1 text-sm text-red-600">{error}</p>
        )}
      </div>
    );
  }
);

Textarea.displayName = 'Textarea';

export default Textarea;
