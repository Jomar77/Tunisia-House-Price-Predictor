/**
 * API client using native fetch.
 * Handles communication with the FastAPI backend.
 */

// Production always calls the site's own /api/v1, which vercel.json rewrites to
// the API. VITE_API_URL only applies in dev, so a stale value set on Vercel
// can't point the live site at an old backend.
const API_BASE_URL = import.meta.env.DEV
  ? import.meta.env.VITE_API_URL || '/api/v1'
  : '/api/v1';

export interface PredictionRequest {
  area: number;
  rooms: number;
  bathrooms: number;
  age: number;
  location: string;
}

export interface PredictionResponse {
  predicted_price: number;
  currency: string;
  location_used: string;
  location_matched: boolean;
  inputs: {
    area: number;
    rooms: number;
    bathrooms: number;
    age: number;
    location: string;
  };
}

export interface MetadataResponse {
  numeric_features: string[];
  supported_locations: string[];
  model_version: string;
  n_features: number;
  currency: string;
  /** Accepted range per numeric input; missing on APIs older than #4. */
  input_ranges?: Partial<Record<NumericField, InputRange>>;
  /** Measured on held-out rows (#22); null or missing if the API can't vouch for them. */
  quality?: ModelQuality | null;
}

export interface QualityFigures {
  n_rows: number;
  median_abs_pct_error: number;
  mae: number;
  share_within_20_pct: number;
}

export interface ModelQuality {
  overall: QualityFigures;
  baseline: QualityFigures | null;
  n_train_rows: number;
  test_rule: string;
  n_test_rows_refused: number;
  currency: string;
}

export type NumericField = 'area' | 'rooms' | 'bathrooms' | 'age';

export interface InputRange {
  min: number;
  max: number;
}

class APIClient {
  private baseURL: string;

  constructor(baseURL: string) {
    this.baseURL = baseURL;
  }

  private async handleResponse<T>(response: Response): Promise<T> {
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
      throw new Error(error.detail || `HTTP ${response.status}: ${response.statusText}`);
    }
    return response.json();
  }

  async predictPrice(request: PredictionRequest): Promise<PredictionResponse> {
    const response = await fetch(`${this.baseURL}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });
    return this.handleResponse<PredictionResponse>(response);
  }

  async getMetadata(): Promise<MetadataResponse> {
    const response = await fetch(`${this.baseURL}/metadata`);
    return this.handleResponse<MetadataResponse>(response);
  }

  async healthCheck(): Promise<{ status: string; service: string; model_loaded: boolean }> {
    const response = await fetch(`${this.baseURL}/health`);
    return this.handleResponse(response);
  }
}

export const apiClient = new APIClient(API_BASE_URL);
