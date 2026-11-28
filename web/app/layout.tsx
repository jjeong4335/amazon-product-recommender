import type { Metadata } from "next";
import { Nav } from "@/components/Nav";
import { AuthProvider } from "@/lib/auth";
import "./globals.css";

export const metadata: Metadata = {
  title: "GameFinder: video game recommendations",
  description: "Search and recommendations over Amazon Reviews 2023 (Video Games).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AuthProvider>
          <Nav />
          <main>{children}</main>
          <footer className="footer">
            Data: Amazon Reviews 2023 (McAuley Lab), Video Games. Portfolio project, not affiliated with Amazon.
          </footer>
        </AuthProvider>
      </body>
    </html>
  );
}
