"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api, getToken, onTokenChange, setToken } from "./api";

type Auth = {
  ready: boolean; // false until localStorage has been read on the client
  signedIn: boolean;
  login: (email: string, password: string) => Promise<void>;
  signup: (email: string, password: string) => Promise<void>;
  logout: () => void;
};

const AuthContext = createContext<Auth | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setTok] = useState<string | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const sync = () => setTok(getToken());
    sync();
    setReady(true);
    return onTokenChange(sync);
  }, []);

  const login = async (email: string, password: string) => {
    const r = await api<{ access_token: string }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
    setToken(r.access_token);
  };

  const signup = async (email: string, password: string) => {
    await api("/auth/signup", { method: "POST", body: JSON.stringify({ email, password }) });
    await login(email, password);
  };

  return (
    <AuthContext.Provider
      value={{ ready, signedIn: !!token, login, signup, logout: () => setToken(null) }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): Auth {
  const a = useContext(AuthContext);
  if (!a) throw new Error("useAuth outside AuthProvider");
  return a;
}
