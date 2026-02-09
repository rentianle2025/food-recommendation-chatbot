/**
 * 菜谱管理：列表（分页 + 语义搜索）、增删改、搜索时展示匹配度。
 */
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import Pagination from './Pagination';

const RECIPE_CATEGORIES = [
  '素菜', '荤菜', '水产', '早餐', '主食', '半成品加工',
  '汤与粥', '饮料', '酱料和其它材料', '甜品',
];

interface Recipe {
  id: string;
  name: string;
  description: string;
  source_path?: string | null;
  image_path?: string | null;
  category?: string | null;
  difficulty?: number | null;
  ingredients?: IngredientItem[];
  steps?: StepItem[];
  servings?: number | null;
  additional_notes?: string[] | null;
  /** 搜索时后端返回的加权相似度，用于展示匹配度徽章 */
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
  source_path: string;
  image_path: string;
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
    source_path: '',
    image_path: '',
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
      const params = new URLSearchParams();
      params.set('limit', String(nextPageSize));
      params.set('offset', String(offset));
      if (nextQ.trim()) params.set('q', nextQ.trim());
      const url = `http://localhost:8000/api/recipes?${params.toString()}`;
      const response = await axios.get(url);
      const list = response.data.recipes || [];
      setRecipes(list);
      setTotal(response.data.total || 0);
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
      source_path: '',
      image_path: '',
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
      source_path: recipe.source_path || '',
      image_path: recipe.image_path || '',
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
        source_path: formData.source_path || null,
        image_path: formData.image_path || null,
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
        // 更新菜谱
        await axios.put(`http://localhost:8000/api/recipes/${editingId}`, recipeData);
      } else {
        // 创建菜谱
        await axios.post('http://localhost:8000/api/recipes', recipeData);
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
      await axios.delete(`http://localhost:8000/api/recipes/${id}`);
      // 删除后可能需要回退页码（例如最后一页删光）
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
          <button
            onClick={openCreateModal}
            className="bg-[var(--primary)] text-white px-6 py-2 rounded-xl hover:opacity-95 transition-opacity shadow-sm"
          >
            添加菜谱
          </button>
        </div>
        <div className="mt-4 flex flex-col md:flex-row md:items-center gap-2">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="搜索：菜名/描述/食材/步骤（语义检索）"
            className="flex-1 border border-[var(--border-soft)] bg-white rounded-xl px-4 py-2.5 focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 text-[var(--warm-ink)] placeholder:text-amber-800/50"
          />
          <div className="flex gap-2">
            <button
              onClick={() => {
                setPage(1);
                fetchRecipes(1, pageSize, q);
              }}
              className="px-4 py-2.5 rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30"
            >
              搜索
            </button>
            <button
              onClick={() => {
                setQ('');
                setPage(1);
                fetchRecipes(1, pageSize, '');
              }}
              className="px-4 py-2.5 rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30"
            >
              清空
            </button>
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
          <div className="flex justify-center items-center h-full">
            <div className="animate-spin rounded-full h-12 w-12 border-2 border-[var(--border-soft)] border-t-[var(--primary)]"></div>
          </div>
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
              pageSizeOptions={[12, 24, 48]}
            />

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {recipes.map(recipe => {
                const hasSim = recipe.similarity != null && !Number.isNaN(Number(recipe.similarity));
                const showBadge = hasSim || q.trim() !== '';
                return (
                <div key={recipe.id} className="bg-white/95 border border-[var(--border-soft)] rounded-xl p-4 hover:shadow-[var(--shadow-soft)] transition-shadow">
                  <div className="flex justify-between items-start gap-2 mb-2">
                    <div className="min-w-0 flex-1">
                      <h3 className="text-lg font-semibold text-[var(--warm-ink)]">{recipe.name}</h3>
                      {showBadge && (
                        <span className="inline-block mt-1.5 px-2.5 py-0.5 rounded-full text-sm font-semibold bg-amber-100 text-amber-800 border border-amber-300/80">
                          {hasSim
                            ? `匹配度 ${(Number(recipe.similarity) * 100).toFixed(1)}%`
                            : '匹配度 --'}
                        </span>
                      )}
                    </div>
                    <div className="shrink-0 flex space-x-2">
                      <button
                        onClick={() => openEditModal(recipe)}
                        className="text-[var(--warm-muted)] hover:text-[var(--primary)]"
                      >
                        ✏️ 
                      </button>
                      <button
                        onClick={() => handleDelete(recipe.id)}
                        className="text-red-500 hover:text-red-600"
                      >
                        🗑️
                      </button>
                    </div>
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
              })}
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
              pageSizeOptions={[12, 24, 48]}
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
              <button
                onClick={() => setIsModalOpen(false)}
                className="text-[var(--warm-muted)] hover:text-[var(--warm-ink)]"
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    菜谱名称
                  </label>
                  <input
                    type="text"
                    name="name"
                    value={formData.name}
                    onChange={handleInputChange}
                    required
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    描述
                  </label>
                  <textarea
                    name="description"
                    value={formData.description}
                    onChange={handleInputChange}
                    rows={3}
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40"
                  ></textarea>
                </div>
                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    分类
                  </label>
                  <select
                    name="category"
                    value={formData.category}
                    onChange={handleInputChange}
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40"
                  >
                    <option value="">请选择</option>
                    {RECIPE_CATEGORIES.map((c) => (
                      <option key={c} value={c}>{c}</option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    难度
                  </label>
                  <select
                    name="difficulty"
                    value={formData.difficulty}
                    onChange={handleInputChange}
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40"
                  >
                    <option value="">请选择</option>
                    <option value="1">★</option>
                    <option value="2">★★</option>
                    <option value="3">★★★</option>
                    <option value="4">★★★★</option>
                    <option value="5">★★★★★</option>
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    份数
                  </label>
                  <input
                    type="number"
                    name="servings"
                    value={formData.servings}
                    onChange={handleInputChange}
                    placeholder="例如: 2"
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    食材（每行一条）
                  </label>
                  <textarea
                    name="ingredients_text"
                    value={formData.ingredients_text}
                    onChange={handleInputChange}
                    rows={5}
                    placeholder="例如：\n* 鱼 1 条\n* 姜丝 适量"
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 whitespace-pre-wrap"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    做法（每行一步）
                  </label>
                  <textarea
                    name="steps_text"
                    value={formData.steps_text}
                    onChange={handleInputChange}
                    rows={6}
                    placeholder="例如：\n姜蒜切碎\n下锅爆香…"
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 whitespace-pre-wrap"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-[var(--warm-ink)] mb-1">
                    附加说明（每行一条）
                  </label>
                  <textarea
                    name="additional_notes_text"
                    value={formData.additional_notes_text}
                    onChange={handleInputChange}
                    rows={2}
                    placeholder="例如：做法参考：…"
                    className="w-full border border-[var(--border-soft)] rounded-xl px-4 py-2 bg-white text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40 focus:border-[var(--primary-soft)]/40 whitespace-pre-wrap"
                  />
                </div>
              </div>

              <div className="mt-6 flex justify-end gap-3">
                <button
                  type="button"
                  onClick={() => setIsModalOpen(false)}
                  className="px-4 py-2 border border-[var(--border-soft)] rounded-xl text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={loading}
                  className="bg-[var(--primary)] text-white px-6 py-2 rounded-xl hover:opacity-95 disabled:opacity-50 disabled:cursor-not-allowed transition-opacity shadow-sm"
                >
                  {loading ? '保存中...' : '保存'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

export default RecipeManager;