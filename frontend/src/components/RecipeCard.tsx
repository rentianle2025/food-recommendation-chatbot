/**
 * 菜谱卡片组件
 */
import React from 'react';
import ReactMarkdown from 'react-markdown';
import Badge from './common/Badge';

interface Recipe {
  id: string;
  name: string;
  description: string;
  category?: string | null;
  difficulty?: number | null;
  ingredients?: Array<{ name?: string | null; text_quantity?: string | null }>;
  similarity?: number | null;
}

interface RecipeCardProps {
  recipe: Recipe;
  showSimilarity?: boolean;
  onEdit?: (recipe: Recipe) => void;
  onDelete?: (id: string) => void;
}

const RecipeCard: React.FC<RecipeCardProps> = ({
  recipe,
  showSimilarity = false,
  onEdit,
  onDelete,
}) => {
  const hasSim = recipe.similarity != null && !Number.isNaN(Number(recipe.similarity));
  const showBadge = showSimilarity;

  return (
    <div className="bg-white/95 border border-[var(--border-soft)] rounded-xl p-4 hover:shadow-[var(--shadow-soft)] transition-shadow">
      <div className="flex justify-between items-start gap-2 mb-2">
        <div className="min-w-0 flex-1">
          <h3 className="text-lg font-semibold text-[var(--warm-ink)]">{recipe.name}</h3>
          {showBadge && (
            <Badge variant="warning" className="mt-1.5">
              {hasSim
                ? `匹配度 ${(Number(recipe.similarity) * 100).toFixed(1)}%`
                : '匹配度 --'}
            </Badge>
          )}
        </div>
        {(onEdit || onDelete) && (
          <div className="shrink-0 flex space-x-2">
            {onEdit && (
              <button
                onClick={() => onEdit(recipe)}
                className="text-[var(--warm-muted)] hover:text-[var(--primary)]"
                aria-label="编辑"
              >
                ✏️
              </button>
            )}
            {onDelete && (
              <button
                onClick={() => onDelete(recipe.id)}
                className="text-red-500 hover:text-red-600"
                aria-label="删除"
              >
                🗑️
              </button>
            )}
          </div>
        )}
      </div>
      
      <div className="text-[var(--warm-muted)] text-sm mb-3 line-clamp-2 [&_p]:my-0.5 [&_strong]:font-bold [&_ul]:list-disc [&_ul]:pl-4 markdown-content">
        <ReactMarkdown>{recipe.description || ''}</ReactMarkdown>
      </div>
      
      {recipe.category && (
        <div className="text-xs text-[var(--warm-muted)] mb-1">
          分类: {recipe.category}
        </div>
      )}
      
      {recipe.difficulty != null && (
        <div className="text-xs text-[var(--warm-muted)] mb-1">
          难度: {'★'.repeat(Math.max(0, Math.min(5, recipe.difficulty)))}{'☆'.repeat(Math.max(0, 5 - Math.min(5, recipe.difficulty)))}
        </div>
      )}
      
      {recipe.ingredients && recipe.ingredients.length > 0 && (
        <div className="text-xs text-[var(--warm-muted)] mb-1 line-clamp-2 [&_strong]:font-bold markdown-content">
          <ReactMarkdown>
            {`食材: ${recipe.ingredients.slice(0, 4).map((i) => i?.name || i?.text_quantity || '').filter(Boolean).join('、')}${recipe.ingredients.length > 4 ? '…' : ''}`}
          </ReactMarkdown>
        </div>
      )}
    </div>
  );
};

export default RecipeCard;
