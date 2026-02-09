/**
 * 通用选择框组件
 */
import React from 'react';

interface SelectProps extends React.SelectHTMLAttributes<HTMLSelectElement> {
  label?: string;
  error?: string;
  options: Array<{ value: string; label: string }>;
}

const Select: React.FC<SelectProps> = ({ label, error, options, className = '', ...props }) => {
  return (
    <div>
      {label && (
        <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
          {label}
        </label>
      )}
      <select
        className={`w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 ${error ? 'border-red-300' : ''} ${className}`}
        {...props}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      {error && (
        <p className="mt-1 text-sm text-red-600">{error}</p>
      )}
    </div>
  );
};

export default Select;
