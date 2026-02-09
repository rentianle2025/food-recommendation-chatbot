/**
 * 菜谱管理：列表（分页 + 语义搜索）、增删改、搜索时展示匹配度。
 */
import React, { useState, useEffect } from 'react';
import RecipeCard from './RecipeCard';
import Pagination from './Pagination';
import LoadingSpinner from './common/LoadingSpinner';
import Button from './common/Button';
import Input from './common/Input';
import Textarea from './common/Textarea';
import Select from './common/Select';
import { api } from '../utils/api';
import { RECIPE_CATEGORIES, DIFFICULTY_OPTIONS, PAGE_SIZE_OPTIONS } from '../utils/constants';

interface Recipe {
  id: string;
  name: string;
  description: string;
  category?: string | null;
  difficulty?: number | null;
  ingredients?: IngredientItem[];
  steps?: StepItem[];
  servings?: number | null;
  additional_notes?: string[] | null;
  similarity?: number | null;
}

interface IngredientItem {
  name?: string | null;
  quantity?: number | null;
  unit?: string | null;
  text_quantity?: string | null;
  notes?: string | null;
}

interface StepItem {
  step?: number | null;
  description?: string | null;
}

interface RecipeFormData {
  name: string;
  description: string;
  category: string;
  difficulty: string;
  ingredients_text: string;
  steps_text: string;
  servings: string;
  additional_notes_text: string;
}

const RecipeManager: React.FC = () => {
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(12);
  const [total, setTotal] = useState(0);
  const [q, setQ] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [formData, setFormData] = useState<RecipeFormData>({
    name: '',
    description: '',
    category: '',
    difficulty: '',
    ingredients_text: '',
    steps_text: '',
    servings: '',
    additional_notes_text: ''
  });
  const [editingId, setEditingId] = useState<string | null>(null);
  const [isModalOpen, setIsModalOpen] = useState(false);

  // 获取菜谱列表（后端分页 + 搜索）
  const fetchRecipes = async (nextPage = page, nextPageSize = pageSize, nextQ = q) => {
    setLoading(true);
    setError(null);
    try {
      const offset = (Math.max(1, nextPage) - 1) * nextPageSize;
      const data = await api.recipes.list({
        limit: nextPageSize,
        offset,
        q: nextQ.trim() || undefined,
      });
      setRecipes(data.recipes || []);
      setTotal(data.total || 0);
    } catch (err) {
      console.error('获取菜谱失败:', err);
      setError('获取菜谱失败，请稍后重试');
    } finally {
      setLoading(false);
    }
  };

  // 初始化时获取菜谱列表
  useEffect(() => {
    fetchRecipes(1, pageSize, q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 处理表单输入变化
  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>) => {
    const { name, value } = e.target;
    setFormData(prev => ({ ...prev, [name]: value }));
  };

  // 打开创建模态框
  const openCreateModal = () => {
    setEditingId(null);
    setFormData({
      name: '',
      description: '',
      category: '',
      difficulty: '',
      ingredients_text: '',
      steps_text: '',
      servings: '',
      additional_notes_text: ''
    });
    setIsModalOpen(true);
  };

  // 打开编辑模态框
  const openEditModal = (recipe: Recipe) => {
    setEditingId(recipe.id);
    setFormData({
      name: recipe.name,
      description: recipe.description,
      category: recipe.category || '',
      difficulty: recipe.difficulty?.toString() || '',
      ingredients_text: Array.isArray(recipe.ingredients)
        ? recipe.ingredients.map((i) => i?.text_quantity || i?.name || '').filter(Boolean).join('\n')
        : '',
      steps_text: Array.isArray(recipe.steps)
        ? recipe.steps.map((s) => s?.description || '').filter(Boolean).join('\n')
        : '',
      servings: recipe.servings?.toString() || '',
      additional_notes_text: Array.isArray(recipe.additional_notes) ? recipe.additional_notes.join('\n') : ''
    });
    setIsModalOpen(true);
  };

  // 提交表单
  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    
    try {
      const ingredients = formData.ingredients_text
        ? formData.ingredients_text.split('\n').map((line) => line.trim()).filter(Boolean).map((line) => ({
            name: '',
            quantity: null,
            unit: null,
            text_quantity: line,
            notes: ''
          }))
        : [];
      const steps = formData.steps_text
        ? formData.steps_text.split('\n').map((line) => line.trim()).filter(Boolean).map((line, idx) => ({
            step: idx + 1,
            description: line
          }))
        : [];

      const recipeData = {
        name: formData.name,
        description: formData.description,
        category: formData.category || null,
        difficulty: formData.difficulty ? parseInt(formData.difficulty) : null,
        servings: formData.servings ? parseInt(formData.servings) : null,
        ingredients,
        steps,
        additional_notes: formData.additional_notes_text
          ? formData.additional_notes_text.split('\n').map(l => l.trim()).filter(Boolean)
          : []
      };

      if (editingId) {
        await api.recipes.update(editingId, recipeData);
      } else {
        await api.recipes.create(recipeData);
      }

      setIsModalOpen(false);
      fetchRecipes(page, pageSize, q);
    } catch (err) {
      console.error('保存菜谱失败:', err);
      setError('保存菜谱失败，请稍后重试');
    } finally {
      setLoading(false);
    }
  };

  // 删除菜谱
  const handleDelete = async (id: string) => {
    if (!window.confirm('确定要删除这个菜谱吗？')) return;
    
    setLoading(true);
    setError(null);
    try {
      await api.recipes.delete(id);
      const nextPage = Math.max(1, page);
      fetchRecipes(nextPage, pageSize, q);
    } catch (err) {
      console.error('删除菜谱失败:', err);
      setError('删除菜谱失败，请稍后重试');
    } finally {
      setLoading(false);
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.min(page, totalPages);

  return (
    <div className="h-full flex flex-col rounded-2xl overflow-hidden bg-[var(--bg-card)] border border-[var(--border-soft)] shadow-[var(--shadow-soft)]">
      {/* 标题区域 */}
      <div className="shrink-0 border-b border-[var(--border-soft)] p-4 md:p-6 bg-white/60">
        <div className="flex justify-between items-center">
          <h2 className="text-xl md:text-2xl font-bold text-[var(--warm-ink)]">
            菜谱管理
          </h2>
          <Button onClick={openCreateModal}>
            添加菜谱
          </Button>
        </div>
        <div className="mt-4 flex flex-col gap-2">
          <Input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="搜索：菜名/描述/食材/步骤（语义检索）"
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                setPage(1);
                fetchRecipes(1, pageSize, q);
              }
            }}
            className="w-full"
          />
          <div className="flex gap-2">
            <Button
              variant="secondary"
              onClick={() => {
                setPage(1);
                fetchRecipes(1, pageSize, q);
              }}
            >
              搜索
            </Button>
            <Button
              variant="secondary"
              onClick={() => {
                setQ('');
                setPage(1);
                fetchRecipes(1, pageSize, '');
              }}
            >
              清空
            </Button>
          </div>
        </div>
        {error && (
          <div className="mt-3 bg-red-50/90 border border-red-200/80 text-red-700 px-4 py-2 rounded-xl">
            {error}
          </div>
        )}
      </div>

      {/* 菜谱列表 */}
      <div className="flex-1 overflow-y-auto p-4 md:p-6">
        {loading ? (
          <LoadingSpinner className="h-full" />
        ) : (
          <div className="space-y-4">
            <Pagination
              page={safePage}
              pageSize={pageSize}
              total={total}
              onPageChange={(p) => {
                setPage(p);
                fetchRecipes(p, pageSize, q);
              }}
              onPageSizeChange={(s) => {
                setPageSize(s);
                setPage(1);
                fetchRecipes(1, s, q);
              }}
              pageSizeOptions={PAGE_SIZE_OPTIONS}
            />

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {recipes.map(recipe => (
                <RecipeCard
                  key={recipe.id}
                  recipe={recipe}
                  showSimilarity={q.trim() !== ''}
                  onEdit={openEditModal}
                  onDelete={handleDelete}
                />
              ))}
            </div>

            <Pagination
              page={safePage}
              pageSize={pageSize}
              total={total}
              onPageChange={(p) => {
                setPage(p);
                fetchRecipes(p, pageSize, q);
              }}
              onPageSizeChange={(s) => {
                setPageSize(s);
                setPage(1);
                fetchRecipes(1, s, q);
              }}
              pageSizeOptions={PAGE_SIZE_OPTIONS}
            />
          </div>
        )}
      </div>

      {/* 模态框 */}
      {isModalOpen && (
        <div className="fixed inset-0 bg-black/40 flex justify-center items-center z-50 p-4">
          <div className="bg-[var(--bg-card)] rounded-2xl p-6 max-w-md w-full max-h-[90vh] overflow-y-auto border border-[var(--border-soft)] shadow-[var(--shadow-soft)]">
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-xl font-bold text-[var(--warm-ink)]">
                {editingId ? '编辑菜谱' : '添加菜谱'}
              </h3>
              <Button
                variant="ghost"
                onClick={() => setIsModalOpen(false)}
                className="px-2"
              >
                ✕
              </Button>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="space-y-4">
                <Input
                  label="菜谱名称"
                  type="text"
                  name="name"
                  value={formData.name}
                  onChange={handleInputChange}
                  required
                />

                <Textarea
                  label="描述"
                  name="description"
                  value={formData.description}
                  onChange={handleInputChange}
                  rows={3}
                />

                <Select
                  label="分类"
                  name="category"
                  value={formData.category}
                  onChange={handleInputChange}
                  options={[
                    { value: '', label: '请选择' },
                    ...RECIPE_CATEGORIES.map(c => ({ value: c, label: c }))
                  ]}
                />

                <Select
                  label="难度"
                  name="difficulty"
                  value={formData.difficulty}
                  onChange={handleInputChange}
                  options={[
                    { value: '', label: '请选择' },
                    ...DIFFICULTY_OPTIONS
                  ]}
                />

                <Input
                  label="份数"
                  type="number"
                  name="servings"
                  value={formData.servings}
                  onChange={handleInputChange}
                  placeholder="例如: 2"
                />

                <Textarea
                  label="食材（每行一条）"
                  name="ingredients_text"
                  value={formData.ingredients_text}
                  onChange={handleInputChange}
                  rows={5}
                  placeholder="例如：\n* 鱼 1 条\n* 姜丝 适量"
                  className="whitespace-pre-wrap"
                />

                <Textarea
                  label="做法（每行一步）"
                  name="steps_text"
                  value={formData.steps_text}
                  onChange={handleInputChange}
                  rows={6}
                  placeholder="例如：\n姜蒜切碎\n下锅爆香…"
                  className="whitespace-pre-wrap"
                />

                <Textarea
                  label="附加说明（每行一条）"
                  name="additional_notes_text"
                  value={formData.additional_notes_text}
                  onChange={handleInputChange}
                  rows={2}
                  placeholder="例如：做法参考：…"
                  className="whitespace-pre-wrap"
                />
              </div>

              <div className="mt-6 flex justify-end gap-3">
                <Button
                  type="button"
                  variant="secondary"
                  onClick={() => setIsModalOpen(false)}
                >
                  取消
                </Button>
                <Button
                  type="submit"
                  disabled={loading}
                >
                  {loading ? '保存中...' : '保存'}
                </Button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

export default RecipeManager;