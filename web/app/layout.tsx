import "@fontsource-variable/anek-bangla/wdth.css";
import "@fontsource/tiro-bangla/400.css";
import "./globals.css";
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "DocMind",
  description: "Ask your documents questions in Bangla or English and check every answer.",
};

export const viewport: Viewport = { themeColor: "#1c2559" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
