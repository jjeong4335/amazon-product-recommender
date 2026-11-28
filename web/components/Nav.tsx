"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/lib/auth";

export function Nav() {
  const { ready, signedIn, logout } = useAuth();
  const path = usePathname();
  const here = (p: string) => (path === p || path.startsWith(p + "/") ? "page" : undefined);
  return (
    <header className="nav">
      <Link href="/" className="brand" aria-current={path === "/" ? "page" : undefined}>GameFinder</Link>
      <nav aria-label="Main">
        <Link href="/search" aria-current={here("/search")} data-testid="nav-search">Search</Link>
        <Link href="/wishlist" aria-current={here("/wishlist")} data-testid="nav-wishlist">Wishlist</Link>
        {ready &&
          (signedIn ? (
            <button className="link" onClick={logout} data-testid="nav-logout">Sign out</button>
          ) : (
            <Link href="/login" aria-current={here("/login")} data-testid="nav-login">Sign in</Link>
          ))}
      </nav>
    </header>
  );
}
