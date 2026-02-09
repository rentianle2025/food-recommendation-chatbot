/** 分页组件：页码、每页条数切换，用于菜谱列表等。 */
interface PaginationProps {
  page: number;
  pageSize: number;
  total: number;
  onPageChange: (nextPage: number) => void;
  onPageSizeChange?: (nextSize: number) => void;
  pageSizeOptions?: number[];
}

function clamp(n: number, min: number, max: number) {
  return Math.max(min, Math.min(max, n));
}

export default function Pagination({
  page,
  pageSize,
  total,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions = [12, 24, 48],
}: PaginationProps) {
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = clamp(page, 1, totalPages);

  const go = (p: number) => onPageChange(clamp(p, 1, totalPages));

  // 简单页码窗口：当前页前后各 2 个
  const windowSize = 2;
  const start = Math.max(1, safePage - windowSize);
  const end = Math.min(totalPages, safePage + windowSize);
  const pages: number[] = [];
  for (let p = start; p <= end; p++) pages.push(p);

  return (
    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
      <div className="text-sm text-[var(--warm-muted)]">
        共 <span className="text-[var(--warm-ink)] font-medium">{total}</span> 条 • 第{' '}
        <span className="text-[var(--warm-ink)] font-medium">{safePage}</span> /{' '}
        <span className="text-[var(--warm-ink)] font-medium">{totalPages}</span> 页
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {onPageSizeChange && (
          <select
            value={pageSize}
            onChange={(e) => onPageSizeChange(parseInt(e.target.value, 10))}
            className="text-sm border border-[var(--border-soft)] bg-white rounded-xl px-2 py-1.5 text-[var(--warm-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--primary-soft)]/40"
            aria-label="每页条数"
          >
            {pageSizeOptions.map((opt) => (
              <option key={opt} value={opt}>
                {opt}/页
              </option>
            ))}
          </select>
        )}

        <button
          onClick={() => go(1)}
          disabled={safePage === 1}
          className="px-3 py-1.5 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30 disabled:opacity-50"
        >
          首页
        </button>
        <button
          onClick={() => go(safePage - 1)}
          disabled={safePage === 1}
          className="px-3 py-1.5 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30 disabled:opacity-50"
        >
          上一页
        </button>

        {start > 1 && (
          <>
            <button
              onClick={() => go(1)}
              className="w-9 h-9 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30"
            >
              1
            </button>
            {start > 2 && <span className="text-[var(--warm-muted)] px-1">…</span>}
          </>
        )}

        {pages.map((p) => (
          <button
            key={p}
            onClick={() => go(p)}
            className={`w-9 h-9 text-sm rounded-xl border ${
              p === safePage
                ? 'border-[var(--primary-soft)]/50 bg-[var(--primary)] text-white'
                : 'border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30'
            }`}
            aria-current={p === safePage ? 'page' : undefined}
          >
            {p}
          </button>
        ))}

        {end < totalPages && (
          <>
            {end < totalPages - 1 && <span className="text-[var(--warm-muted)] px-1">…</span>}
            <button
              onClick={() => go(totalPages)}
              className="w-9 h-9 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30"
            >
              {totalPages}
            </button>
          </>
        )}

        <button
          onClick={() => go(safePage + 1)}
          disabled={safePage === totalPages}
          className="px-3 py-1.5 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30 disabled:opacity-50"
        >
          下一页
        </button>
        <button
          onClick={() => go(totalPages)}
          disabled={safePage === totalPages}
          className="px-3 py-1.5 text-sm rounded-xl border border-[var(--border-soft)] bg-white text-[var(--warm-ink)] hover:bg-[var(--primary-light)]/30 disabled:opacity-50"
        >
          末页
        </button>
      </div>
    </div>
  );
}

