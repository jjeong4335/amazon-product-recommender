import type { Metadata } from "next";
import { Atkinson_Hyperlegible, Chakra_Petch } from "next/font/google";
import { Nav } from "@/components/Nav";
import { AuthProvider } from "@/lib/auth";
import "./globals.css";

const display = Chakra_Petch({ subsets: ["latin"], weight: ["500", "600", "700"], variable: "--font-display" });
const body = Atkinson_Hyperlegible({ subsets: ["latin"], weight: ["400", "700"], variable: "--font-body" });

export const metadata: Metadata = {
  title: "GameFinder: a measured video game recommender",
  description: "Recommendations, semantic search and a wishlist over 814,586 Amazon video game reviews, with every result measured.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable}`}>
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
