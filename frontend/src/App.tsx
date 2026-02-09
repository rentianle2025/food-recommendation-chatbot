/**
 * 根组件：美食推荐（对话） + 菜谱管理 双 Tab。
 */
import { useState } from 'react';
import ChatWindow from './components/ChatWindow';
import RecipeManager from './components/RecipeManager';

export interface Message {
  id: number;
  content: string;
  isUser: boolean;
}

function App() {
  const [activeTab, setActiveTab] = useState<'chat' | 'recipes'>('chat');
  const [messages, setMessages] = useState<Message[]>([
    { id: 1, content: '你好！我是你的美食推荐助手。说说你想吃什么或口味偏好，我会先问清人数、几菜几汤和忌口，再给你配一桌菜～', isUser: false }
  ]);

  return (
    <div className="app-bg h-screen flex flex-col text-[var(--warm-ink)] overflow-hidden">
      <div className="relative z-10 flex-1 flex flex-col w-full min-h-0 overflow-hidden">
        {/* 简洁标题 + 导航 */}
        <header className="shrink-0 pt-6 pb-4 px-4">
          <div className="max-w-2xl mx-auto flex flex-col items-center gap-4">
            <div className="flex items-center gap-2">
              <span className="text-3xl" aria-hidden>🍳</span>
              <h1 className="text-2xl font-bold text-[var(--warm-ink)] tracking-tight">
                美食推荐助手
              </h1>
            </div>
            <nav className="flex gap-2 p-1 rounded-2xl bg-white/70 shadow-[var(--shadow-soft)] border border-[var(--border-soft)]">
              <button
                onClick={() => setActiveTab('chat')}
                className={`px-5 py-2 rounded-xl text-sm font-medium transition-all ${activeTab === 'chat'
                  ? 'bg-[var(--primary)] text-white shadow-sm'
                  : 'text-[var(--warm-muted)] hover:bg-[var(--primary-light)]/50'}`}
              >
                美食推荐
              </button>
              <button
                onClick={() => setActiveTab('recipes')}
                className={`px-5 py-2 rounded-xl text-sm font-medium transition-all ${activeTab === 'recipes'
                  ? 'bg-[var(--primary)] text-white shadow-sm'
                  : 'text-[var(--warm-muted)] hover:bg-[var(--primary-light)]/50'}`}
              >
                菜谱管理
              </button>
            </nav>
          </div>
        </header>

        <main className="flex-1 min-h-0 w-full max-w-5xl mx-auto px-4 pb-6 overflow-hidden">
          {activeTab === 'chat' ? (
            <ChatWindow messages={messages} setMessages={setMessages} />
          ) : (
            <RecipeManager />
          )}
        </main>

        <footer className="shrink-0 text-center text-sm text-[var(--warm-muted)] py-4">
          <p>Powered by AI · 为你找到心仪的美食</p>
        </footer>
      </div>
    </div>
  );
}

export default App;
