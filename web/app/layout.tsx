import type { Metadata } from "next";
import { Source_Sans_3 } from "next/font/google";
import { Nav } from "@/components/Nav";
import { AuthProvider } from "@/lib/auth";
import "./globals.css";

const sans = Source_Sans_3({ subsets: ["latin"], weight: ["400", "600", "700"], variable: "--font-sans" });

export const metadata: Metadata = {
  title: "GameFinder: a measured video game recommender",
  description: "Recommendations, semantic search and a wishlist over 814,586 Amazon video game reviews, with every result measured.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={sans.variable}>
      <body>
        <AuthProvider>
          <Nav />
          <main>{children}</main>
          <footer className="footer">
            <p>
              Data: Amazon Reviews 2023 (Hou et al., McAuley Lab), Video Games. Product images load from Amazon&apos;s
              servers and belong to their owners. A non-commercial portfolio project, not affiliated with Amazon.
            </p>
          </footer>
        </AuthProvider>
      </body>
    </html>
  );
}
