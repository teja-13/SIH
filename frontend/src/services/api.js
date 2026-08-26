import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';
export const API_ORIGIN = API_BASE_URL.startsWith('http')
  ? API_BASE_URL.replace(/\/api\/?$/, '')
  : '';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Accept': 'application/json',
  },
});

export const getHealthStatus = async () => {
  const response = await apiClient.get('/health');
  return response.data;
};

export const submitDiagnosis = async (formData) => {
  const response = await apiClient.post('/diagnosis/predict', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return response.data;
};

export const getDiagnosisHistory = async (params = {}) => {
  const response = await apiClient.get('/history', { params });
  return response.data;
};

export const getDiagnosisById = async (id) => {
  const response = await apiClient.get(`/history/${id}`);
  return response.data;
};

export const getPatients = async () => {
  const response = await apiClient.get('/patients');
  return response.data;
};

export const getAssetUrl = (assetPath) => (
  assetPath?.startsWith('http') ? assetPath : `${API_ORIGIN}${assetPath}`
);

export default apiClient;
