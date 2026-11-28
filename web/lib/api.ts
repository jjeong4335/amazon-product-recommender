// Thin client for the FastAPI service (proxied at /api by next.config.mjs).

export type Item = {
  item_id: string;
  title: string;
  platform?: string | null;
  main_category?: string | null;
  price?: number | null;
  image_url?: string | null;
  rating?: number | null; // Amazon star rating (2023 snapshot), display only
  rating_count?: number | null;
  score?: number | null;
  rank?: number;
  because?: { item_id: string; title?: string | null } | null;
};

// GET /items/{id}: the product page
export type ItemPage = Item & {
  kind?: "game" | "console" | "accessory" | "other" | null;
  description?: string | null;
  features: string[];
  release_date?: string | null; // ISO date
  date_source?: "release" | "first_available" | null;
  rated?: string | null;
  publisher?: string | null;
  manufacturer?: string | null;
  reviews?: number | null;
  mean_rating?: number | null;
  first_review?: string | null;
  last_review?: string | null;
};

export type SearchMode = "semantic" | "keyword" | "hybrid";

export type RecList = {
  model_version: string;
  source: "personalized" | "fallback_cold_start" | "wishlist" | "wishlist+fallback";
  items: Item[];
  wishlist_size?: number;
};

const TOKEN_KEY = "recsys_token";
const TOKEN_EVENT = "recsys-token";

export function getToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable: the session just won't persist */
  }
  window.dispatchEvent(new Event(TOKEN_EVENT));
}

export function onTokenChange(cb: () => void): () => void {
  window.addEventListener(TOKEN_EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(TOKEN_EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body) headers.set("content-type", "application/json");
  const token = getToken();
  if (token) headers.set("authorization", `Bearer ${token}`);
  const res = await fetch(`/api${path}`, { ...init, headers, cache: "no-store" });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : "Request was rejected";
    } catch {
      /* not JSON */
    }
    if (res.status === 401 && token) setToken(null); // expired or invalid: sign out
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const itemPath = (id: string) => `/item/${encodeURIComponent(id)}`;

export const sourceLabel: Record<RecList["source"], string> = {
  personalized: "Personalised",
  wishlist: "Based on your wishlist",
  "wishlist+fallback": "Based on your wishlist, topped up with trending games",
  fallback_cold_start: "Trending now",
};
