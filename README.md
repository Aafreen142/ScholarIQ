<div align="center">

<img src="public/icon.svg" alt="ScholarIQ Logo" width="80" height="80" />

# ScholarIQ

**AI-powered academic research workspace & PWA powered by Google Gemini and RAG.**

[![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-007ACC?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-AI-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![PWA Ready](https://img.shields.io/badge/PWA-Ready-5A0FC8?style=for-the-badge&logo=pwa&logoColor=white)](https://web.dev/progressive-web-apps/)

</div>

---

## 📋 GitHub Repository Metadata

> **Repository Description (Copy for GitHub "About" section):**
> ```text
> AI-powered academic research workspace & PWA built with React, TypeScript, and Google Gemini for RAG paper chat, literature reviews, study comparisons, and citation management.
> ```

> **Topics:**
> `ai` `academic-research` `rag` `google-gemini` `react` `typescript` `pwa` `literature-review` `citation-manager` `vite`

---

## ✨ Features

- **🏠 Landing & Overview (`WebsiteHomeView`)** — Clean entry page introducing workflows and quick-start actions.
- **📚 Smart Paper Library (`LibraryView`)** — Organize, search, and manage uploaded research papers and PDFs.
- **🔍 Deep Paper Analysis (`PaperDetailView`)** — Extract summaries, key findings, methodologies, and structured insights from individual papers.
- **💬 RAG Research Workspace (`RagWorkspaceView`)** — Chat across your entire library using custom vector embeddings (`vectorStore.ts`) and Gemini (`gemini.ts`) for citation-backed answers.
- **⚖️ Side-by-Side Study Comparison (`CompareStudiesView`)** — Compare methodologies, sample sizes, outcomes, and limitations across multiple studies.
- **📝 Automated Literature Review (`LiteratureReviewView`)** — Synthesize themes, consensus, and research gaps across selected papers.
- **✍️ Academic Grammar & Writing Editor (`GrammarEditorView`)** — Refine manuscripts and essays for scholarly tone, clarity, and grammar.
- **📖 Citations & Reports (`CitationsReportsView`)** — Generate formatted bibliographies (`citations.ts`) and export structured research reports.
- **📱 Progressive Web App (`PWAInstallButton` & `usePWAInstall`)** — Install ScholarIQ natively on desktop and mobile devices.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React, TypeScript, Vite, CSS, `vite-plugin-pwa` |
| **Backend** | Node.js / Express (`server.ts`), Bun & npm support |
| **AI & Search** | Google Gemini API (`@google/genai`), Custom Vector Store (`vectorStore.ts`) |

---

## 🚀 Getting Started

### Prerequisites

- [Bun](https://bun.sh/) or [Node.js](https://nodejs.org/) (v18+)
- A **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/ScholarIQ.git
cd ScholarIQ
```

### 2. Install Dependencies

```bash
# Using Bun
bun install

# Or using npm
npm install
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Update `.env` with your API key:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
PORT=3000
```

### 4. Run the Development Server

```bash
# Using Bun
bun run dev

# Or using npm
npm run dev
```

Visit `http://localhost:3000` in your browser. Click **Install App** in the navigation bar to install ScholarIQ as a standalone PWA.

---

## 📂 Project Structure

<details>
<summary>Click to expand directory tree</summary>

```text
ScholarIQ/
├── public/
│   ├── apple-touch-icon.png       # iOS home screen icon
│   ├── icon.svg                   # Vector app icon
│   ├── pwa-192x192.png            # PWA manifest icon (192x192)
│   ├── pwa-512x512.png            # PWA manifest icon (512x512)
│   └── pwa-maskable-512x512.png   # Maskable PWA icon
├── server/
│   ├── gemini.ts                  # Google Gemini API integration & prompt orchestration
│   └── vectorStore.ts             # Embeddings & vector similarity search for RAG
├── src/
│   ├── assets/images/             # UI imagery & branding assets
│   ├── components/
│   │   ├── CitationsReportsView.tsx
│   │   ├── CompareStudiesView.tsx
│   │   ├── GrammarEditorView.tsx
│   │   ├── LibraryView.tsx
│   │   ├── LiteratureReviewView.tsx
│   │   ├── MarkdownRenderer.tsx
│   │   ├── PWAInstallButton.tsx
│   │   ├── PaperDetailView.tsx
│   │   ├── RagWorkspaceView.tsx
│   │   ├── UploadModal.tsx
│   │   └── WebsiteHomeView.tsx
│   ├── hooks/
│   │   └── usePWAInstall.ts       # PWA installation prompt hook
│   ├── utils/
│   │   └── citations.ts           # Citation formatting utilities
│   ├── App.tsx                    # Main application layout & routing
│   ├── index.css                  # Global styles
│   ├── main.tsx                   # React DOM entry point
│   └── types.ts                   # TypeScript interfaces & data models
├── server.ts                      # Backend Express/Node server
├── index.html                     # HTML entry template
├── metadata.json                  # Application metadata
├── package.json                   # Project dependencies & scripts
├── tsconfig.json                  # TypeScript configuration
└── vite.config.ts                 # Vite & PWA plugin configuration
```

</details>

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the license specified in `package.json` / `metadata.json`.
