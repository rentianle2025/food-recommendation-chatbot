/**
 * 通用徽章组件
 */
import React from 'react';

interface BadgeProps {
  children: React.ReactNode;
  variant?: 'primary' | 'warning' | 'info';
  className?: string;
}

const Badge: React.FC<BadgeProps> = ({ children, variant = 'primary', className = '' }) => {
  const variantStyles = {
    primary: 'bg-[var(--primary-light)]/50 text-[var(--warm-ink)]',
    warning: 'bg-amber-100/80 text-[var(--warm-ink)]',
    info: 'bg-blue-100/80 text-[var(--warm-ink)]',
  };

  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs ${variantStyles[variant]} ${className}`}>
      {children}
    </span>
  );
};

export default Badge;
