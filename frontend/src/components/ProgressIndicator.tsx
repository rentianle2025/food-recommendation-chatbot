/**
 * 步骤进度指示器组件：显示三个步骤（几菜几汤、偏好、忌口），完成时显示勾选
 */
import React from 'react';
import Badge from './common/Badge';

interface StepCompletion {
  step1: boolean;
  step2: boolean;
  step3: boolean;
}

interface ProgressIndicatorProps {
  step: number;
  totalSteps: number;
  stepCompletion?: StepCompletion;
  context?: {
    people_count?: number | null;
    dish_count?: number | null;
    soup_count?: number | null;
    avoid_foods?: string[];
    preferences?: string[];
  };
}

const ProgressIndicator: React.FC<ProgressIndicatorProps> = ({
  step,
  totalSteps,
  stepCompletion,
  context,
}) => {
  // 如果没有 stepCompletion，根据 context 推断
  const completion = stepCompletion || {
    step1: !!(context?.people_count != null && context?.dish_count != null),
    step2: !!(context?.avoid_foods && context.avoid_foods.length > 0),
    step3: !!(context?.preferences && context.preferences.length > 0),
  };

  return (
    <div className="shrink-0 border-b border-[var(--border-soft)] bg-white/60 px-4 py-3 flex flex-col gap-3">
      <div className="flex items-center justify-between text-sm">
        <span className="text-[var(--warm-muted)]">
          步骤 <span className="font-medium text-[var(--primary)]">{step}</span> / {totalSteps}
        </span>
      </div>
      
      {/* 三个步骤展开显示 */}
      <div className="flex gap-2">
        {/* 步骤1: 几菜几汤 */}
        <div className="flex items-center gap-2">
          <div className={`w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 ${
            completion.step1 
              ? 'bg-[var(--primary)] text-white' 
              : 'border-2 border-[var(--border-soft)] bg-white'
          }`}>
            {completion.step1 && <span className="text-xs">✓</span>}
          </div>
          <span className={`text-sm ${completion.step1 ? 'text-[var(--warm-ink)]' : 'text-[var(--warm-muted)]'}`}>
            几菜几汤
          </span>
          {completion.step1 && context && (
            <div className="flex flex-wrap gap-1.5 ml-2">
              {context.people_count != null && (
                <Badge variant="primary" className="text-xs px-2 py-0.5">
                  {context.people_count} 人
                </Badge>
              )}
              {context.dish_count != null && (
                <Badge variant="primary" className="text-xs px-2 py-0.5">
                  {context.dish_count} 菜 {context.soup_count ? `+ ${context.soup_count} 汤` : ''}
                </Badge>
              )}
            </div>
          )}
        </div>

        {/* 步骤2: 偏好 */}
        <div className="flex items-center gap-2">
          <div className={`w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 ${
            completion.step3 
              ? 'bg-[var(--primary)] text-white' 
              : 'border-2 border-[var(--border-soft)] bg-white'
          }`}>
            {completion.step3 && <span className="text-xs">✓</span>}
          </div>
          <span className={`text-sm ${completion.step3 ? 'text-[var(--warm-ink)]' : 'text-[var(--warm-muted)]'}`}>
            偏好
          </span>
          {completion.step3 && context?.preferences && context.preferences.length > 0 && (
            <div className="flex flex-wrap gap-1.5 ml-2">
              <Badge variant="primary" className="text-xs px-2 py-0.5">
                {context.preferences.join('、')}
              </Badge>
            </div>
          )}
        </div>

        {/* 步骤3: 忌口 */}
        <div className="flex items-center gap-2">
          <div className={`w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 ${
            completion.step2 
              ? 'bg-[var(--primary)] text-white' 
              : 'border-2 border-[var(--border-soft)] bg-white'
          }`}>
            {completion.step2 && <span className="text-xs">✓</span>}
          </div>
          <span className={`text-sm ${completion.step2 ? 'text-[var(--warm-ink)]' : 'text-[var(--warm-muted)]'}`}>
            忌口
          </span>
          {completion.step2 && context?.avoid_foods && context.avoid_foods.length > 0 && (
            <div className="flex flex-wrap gap-1.5 ml-2">
              <Badge variant="warning" className="text-xs px-2 py-0.5">
                {context.avoid_foods.join('、')}
              </Badge>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default ProgressIndicator;
