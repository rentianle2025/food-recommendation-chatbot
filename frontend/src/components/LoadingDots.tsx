/**
 * 加载中的三个点动画组件
 */
import React from 'react';

const LoadingDots: React.FC = () => {
  return (
    <div className="flex justify-start mb-4">
      <div className="rounded-2xl rounded-bl-md px-4 py-3 bg-amber-50/90 border border-amber-200/60">
        <div className="flex space-x-1.5">
          <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
          <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
          <div className="w-2 h-2 bg-[var(--primary-soft)] rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
        </div>
      </div>
    </div>
  );
};

export default LoadingDots;
