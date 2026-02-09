/**
 * API 工具函数
 */
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

export const api = {
  conversation: {
    send: async (sessionId: string, message: string) => {
      const response = await axios.post(`${API_BASE_URL}/api/conversation`, {
        session_id: sessionId,
        message: message.trim(),
      });
      return response.data;
    },
  },
  recipes: {
    list: async (params: { limit: number; offset: number; q?: string }) => {
      const urlParams = new URLSearchParams();
      urlParams.set('limit', String(params.limit));
      urlParams.set('offset', String(params.offset));
      if (params.q?.trim()) {
        urlParams.set('q', params.q.trim());
      }
      const response = await axios.get(`${API_BASE_URL}/api/recipes?${urlParams.toString()}`);
      return response.data;
    },
    create: async (recipeData: any) => {
      const response = await axios.post(`${API_BASE_URL}/api/recipes`, recipeData);
      return response.data;
    },
    update: async (id: string, recipeData: any) => {
      const response = await axios.put(`${API_BASE_URL}/api/recipes/${id}`, recipeData);
      return response.data;
    },
    delete: async (id: string) => {
      await axios.delete(`${API_BASE_URL}/api/recipes/${id}`);
    },
  },
};
