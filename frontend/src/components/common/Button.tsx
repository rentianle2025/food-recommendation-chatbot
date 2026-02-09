/**
 * 通用按钮组件
 */
import React from 'react';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
  size?: 'sm' | 'md' | 'lg';
  children: React.ReactNode;
}

const Button: React.FC<ButtonProps> = ({
  variant = 'primary',
  size = 'md',
  children,
  className = '',
  disabled,
  ...props
}) => {
  const variantStyles = {
    primary: 'bg-[var(--primary)] text-white hover:opacity-95 shadow-sm',
    secondary: 'border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30',
    danger: 'bg-red-500 text-white hover:bg-red-600',
    ghost: 'text-[var(--warm-muted)] hover:text-[var(--primary)] hover:bg-[var(--primary-light)]/40',
  };

  const sizeStyles = {
    sm: 'px-3 py-1.5 text-sm',
    md: 'px-4 py-2 text-base',
    lg: 'px-6 py-3 text-lg',
  };

  return (
    <button
      className={`rounded-xl font-medium transition-opacity disabled:opacity-50 disabled:cursor-not-allowed ${variantStyles[variant]} ${sizeStyles[size]} ${className}`}
      disabled={disabled}
      {...props}
    >
      {children}
    </button>
  );
};

export default Button;
