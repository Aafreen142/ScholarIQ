import crypto from 'crypto';
import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import http from 'http';
import multer from 'multer';
import path from 'path';
import { extractText } from 'unpdf';
import {
  analyzePaperContent,
  answerGroundedQuestion,
  compareResearchStudies,
  editGrammarAndStyle,
  embedQuery,
  embedTexts,
  extractTextFromPdfWithGemini,
  generateCustomPaperSynthesis,
  generateLiteratureReviewContent,
  generateResearchReportContent,
  transcribeSpokenAudio,
} from './server/gemini.ts';
import {
  addComparison,
  addPaperWithChunks,
  addSavedDoc,
  appendChatMessages,
  buildCitationBundle,
  chunkPages,
  clearChatHistory,
  createFolder,
  deleteFolder,
  deletePaper,
  deleteSavedDoc,
  getChatHistory,
  getChunksByPaperId,
  getComparisons,
  getFolders,
  getPaperById,
  getPapers,
  getSavedDocs,
  renameFolder,
  searchVectors,
  sortPapersByAuthorLastName,
  updatePaper,
} from './server/vectorStore.ts';
import type {
  GrammarStyleMode,
  Paper,
  PaperChunk,
  RagCitation,
  RagMessage,
} from './src/types.ts';

dotenv.config();

const PORT = 3000;
const ALLOWED_EXTENSIONS = new Set([
  '.pdf',
  '.txt',
  '.md',
  '.markdown',
  '.csv',
  '.json',
]);

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 25 * 1024 * 1024,
    files: 10,
  },
});

async function extractPagesFromBuffer(
  buffer: Buffer,
  fileName: string,
  mimeType: string
): Promise<string[]> {
  const ext = path.extname(fileName).toLowerCase();
  const isPdf = ext === '.pdf' || mimeType === 'application/pdf';

  if (isPdf) {
    try {
      const uint8 = new Uint8Array(buffer);
      const result = await extractText(uint8, { mergePages: false });
      const rawPages = Array.isArray(result.text)
        ? result.text
        : [String(result.text ?? '')];
      const cleaned = rawPages.map((p) => p.trim()).filter(Boolean);
      const totalChars = cleaned.reduce((acc, p) => acc + p.length, 0);
      if (totalChars >= 120) {
        return cleaned;
      }
    } catch {
      // Fall back to multimodal PDF extraction
    }

    const geminiPages = await extractTextFromPdfWithGemini(buffer);
    if (geminiPages.length > 0) {
      return geminiPages;
    }
    throw new Error(
      `Could not extract readable text from PDF "${fileName}".`
    );
  }

  const text = buffer.toString('utf-8').trim();
  if (!text) {
    throw new Error(`Uploaded file "${fileName}" appears to be empty.`);
  }
  // Split long plain-text documents into logical ~3,000-char virtual pages for citation grounding
  const pageSize = 3000;
  const pages: string[] = [];
  for (let i = 0; i < text.length; i += pageSize) {
    pages.push(text.slice(i, i + pageSize));
  }
  return pages;
}

async function ingestDocumentPages(params: {
  pages: string[];
  fileName: string;
  fileType: string;
  folderId: string | null;
  tags: string[];
}): Promise<Paper> {
  const { pages, fileName, fileType, folderId, tags } = params;
  const fullText = pages.join('\n\n');
  const wordCount = fullText.split(/\s+/).filter(Boolean).length;

  const rawChunks = chunkPages(pages);
  if (rawChunks.length === 0) {
    throw new Error(`No indexable text chunks found in "${fileName}".`);
  }

  const [analysis, embeddings] = await Promise.all([
    analyzePaperContent(fullText, fileName),
    embedTexts(rawChunks.map((c) => c.text)),
  ]);

  const paperId = `paper-${crypto.randomUUID().slice(0, 10)}`;
  const mergedTags = Array.from(
    new Set([
      ...tags.map((t) => t.trim()).filter(Boolean),
      ...(tags.length === 0 ? analysis.suggestedTags : []),
    ])
  ).slice(0, 8);

  const paper: Paper = {
    id: paperId,
    title: analysis.title,
    authors: analysis.authors,
    year: analysis.year,
    venue: analysis.venue,
    doi: analysis.doi,
    abstract: analysis.abstract,
    folderId,
    tags: mergedTags,
    fileName,
    fileType,
    pageCount: pages.length,
    wordCount,
    chunkCount: rawChunks.length,
    createdAt: new Date().toISOString(),
    summary: analysis.summary,
    fullText,
  };

  const chunks: PaperChunk[] = rawChunks.map((rc, idx) => ({
    id: `chunk-${paperId}-${idx}`,
    paperId,
    chunkIndex: rc.chunkIndex,
    pageNumber: rc.pageNumber,
    sectionTitle: rc.sectionTitle,
    text: rc.text,
    embedding: embeddings[idx],
  }));

  addPaperWithChunks(paper, chunks);
  const { fullText: _ft, ...paperWithoutFullText } = paper;
  return paperWithoutFullText;
}

async function startServer() {
  const app = express();
  const httpServer = http.createServer(app);
  app.use(express.json({ limit: '10mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.get('/api/library', (_req, res) => {
    const papers = getPapers(true);
    const folders = getFolders();
    const savedDocs = getSavedDocs();
    const comparisons = getComparisons();
    const chatHistory = getChatHistory();
    const totalChunks = papers.reduce((sum, p) => sum + p.chunkCount, 0);
    const totalWords = papers.reduce((sum, p) => sum + p.wordCount, 0);

    res.json({
      papers,
      folders,
      savedDocs,
      comparisons,
      chatHistory,
      stats: {
        paperCount: papers.length,
        totalChunks,
        totalWords,
        folderCount: folders.length,
      },
    });
  });

  app.get('/api/papers/:id', (req, res) => {
    const paper = getPaperById(req.params.id);
    if (!paper) {
      res.status(404).json({ error: 'Paper not found.' });
      return;
    }
    const chunks = getChunksByPaperId(paper.id).map(
      ({ embedding: _emb, ...rest }) => rest
    );
    const citations = buildCitationBundle(paper);
    res.json({ paper, chunks, citations });
  });

  app.get('/api/papers/:id/citations', (req, res) => {
    const paper = getPaperById(req.params.id);
    if (!paper) {
      res.status(404).json({ error: 'Paper not found.' });
      return;
    }
    res.json(buildCitationBundle(paper));
  });

  app.post(
    '/api/papers/upload',
    upload.array('files', 10),
    async (req, res) => {
      try {
        const files = req.files as Express.Multer.File[] | undefined;
        if (!files || files.length === 0) {
          res.status(400).json({ error: 'Please select at least one file to upload.' });
          return;
        }

        const folderIdRaw =
          typeof req.body?.folderId === 'string' ? req.body.folderId.trim() : '';
        const folderId = folderIdRaw ? folderIdRaw : null;
        const tagsRaw: string =
          typeof req.body?.tags === 'string' ? req.body.tags : '';
        const tags = tagsRaw
          .split(',')
          .map((t: string) => t.trim())
          .filter(Boolean);

        const ingested: Paper[] = [];
        for (const file of files) {
          const ext = path.extname(file.originalname).toLowerCase();
          if (!ALLOWED_EXTENSIONS.has(ext)) {
            res.status(400).json({
              error: `Unsupported file type "${ext}". Supported formats: PDF, TXT, MD, CSV, JSON.`,
            });
            return;
          }

          const pages = await extractPagesFromBuffer(
            file.buffer,
            file.originalname,
            file.mimetype
          );
          const paper = await ingestDocumentPages({
            pages,
            fileName: file.originalname,
            fileType: ext.replace('.', '').toUpperCase(),
            folderId,
            tags,
          });
          ingested.push(paper);
        }

        res.json({ papers: ingested });
      } catch (err: unknown) {
        const message =
          err instanceof Error ? err.message : 'Could not upload this document.';
        res.status(500).json({ error: message });
      }
    }
  );

  app.post('/api/papers/ingest-text', async (req, res) => {
    try {
      const { title, text, folderId, tags } = req.body as {
        title?: string;
        text?: string;
        folderId?: string | null;
        tags?: string[];
      };

      if (!text || typeof text !== 'string' || text.trim().length < 50) {
        res.status(400).json({
          error: 'Please provide at least 50 characters of document text.',
        });
        return;
      }

      const cleanText = text.trim();
      const pageSize = 3000;
      const pages: string[] = [];
      for (let i = 0; i < cleanText.length; i += pageSize) {
        pages.push(cleanText.slice(i, i + pageSize));
      }

      const paper = await ingestDocumentPages({
        pages,
        fileName: `${(title?.trim() || 'research-note').slice(0, 60)}.txt`,
        fileType: 'TEXT',
        folderId: folderId || null,
        tags: Array.isArray(tags) ? tags : [],
      });

      res.json({ paper });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Could not process this text.';
      res.status(500).json({ error: message });
    }
  });

  app.patch('/api/papers/:id', (req, res) => {
    const { folderId, tags, title, authors, year, venue, doi } = req.body as {
      folderId?: string | null;
      tags?: string[];
      title?: string;
      authors?: string[];
      year?: string;
      venue?: string;
      doi?: string;
    };

    const updated = updatePaper(req.params.id, {
      ...(folderId !== undefined ? { folderId } : {}),
      ...(Array.isArray(tags)
        ? { tags: tags.map((t) => String(t).trim()).filter(Boolean) }
        : {}),
      ...(typeof title === 'string' && title.trim() ? { title: title.trim() } : {}),
      ...(Array.isArray(authors) ? { authors } : {}),
      ...(typeof year === 'string' ? { year: year.trim() } : {}),
      ...(typeof venue === 'string' ? { venue: venue.trim() } : {}),
      ...(typeof doi === 'string' ? { doi: doi.trim() } : {}),
    });

    if (!updated) {
      res.status(404).json({ error: 'Paper not found.' });
      return;
    }
    const { fullText: _ft, ...clean } = updated;
    res.json({ paper: clean });
  });

  app.delete('/api/papers/:id', (req, res) => {
    const ok = deletePaper(req.params.id);
    if (!ok) {
      res.status(404).json({ error: 'Paper not found.' });
      return;
    }
    res.json({ deleted: true });
  });

  app.post('/api/papers/:id/synthesize', async (req, res) => {
    try {
      const paper = getPaperById(req.params.id);
      if (!paper) {
        res.status(404).json({ error: 'Paper not found.' });
        return;
      }
      const mode = req.body?.mode as 'technical' | 'plain-language' | 'critique';
      if (!['technical', 'plain-language', 'critique'].includes(mode)) {
        res.status(400).json({ error: 'Invalid synthesis mode.' });
        return;
      }

      const queryText =
        mode === 'technical'
          ? 'methodology architecture algorithm equations experimental setup hyperparameters ablations'
          : mode === 'plain-language'
            ? 'research objective main contribution key terms concepts impact'
            : 'limitations baselines assumptions confounding factors reproducibility';
      const queryVec = await embedQuery(queryText);
      const hits = searchVectors(queryVec, {
        paperIds: [paper.id],
        topK: 8,
        minScore: 0.05,
      });

      const synthesis = await generateCustomPaperSynthesis(paper, mode, hits);
      res.json({ synthesis, mode });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to generate summary.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/folders', (req, res) => {
    const { name, description } = req.body as {
      name?: string;
      description?: string;
    };
    if (!name || typeof name !== 'string' || !name.trim()) {
      res.status(400).json({ error: 'Subject name is required.' });
      return;
    }
    const existing = getFolders().find(
      (f) => f.name.toLowerCase() === name.trim().toLowerCase()
    );
    if (existing) {
      res.json({ folder: existing });
      return;
    }
    const folder = createFolder(name, description);
    res.json({ folder });
  });

  app.patch('/api/folders/:id', (req, res) => {
    const { name } = req.body as { name?: string };
    if (!name || typeof name !== 'string' || !name.trim()) {
      res.status(400).json({ error: 'Subject name is required.' });
      return;
    }
    const folder = renameFolder(req.params.id, name);
    if (!folder) {
      res.status(404).json({ error: 'Subject not found.' });
      return;
    }
    res.json({ folder });
  });

  app.delete('/api/folders/:id', (req, res) => {
    const ok = deleteFolder(req.params.id);
    if (!ok) {
      res.status(404).json({ error: 'Subject not found.' });
      return;
    }
    res.json({ deleted: true });
  });

  app.post('/api/search', async (req, res) => {
    try {
      const { query, folderId, tag, paperIds, topK } = req.body as {
        query?: string;
        folderId?: string | null;
        tag?: string;
        paperIds?: string[];
        topK?: number;
      };

      if (!query || typeof query !== 'string' || !query.trim()) {
        res.status(400).json({ error: 'Search query is required.' });
        return;
      }

      const queryEmbedding = await embedQuery(query.trim());
      const hits = searchVectors(queryEmbedding, {
        folderId: folderId ?? undefined,
        tag,
        paperIds,
        topK: Math.min(Math.max(Number(topK) || 10, 1), 25),
        minScore: 0.1,
      });

      res.json({ hits });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Search could not be completed.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/rag/ask', async (req, res) => {
    try {
      const { question, paperIds, folderId, tag, topK } = req.body as {
        question?: string;
        paperIds?: string[];
        folderId?: string | null;
        tag?: string;
        topK?: number;
      };

      if (!question || typeof question !== 'string' || !question.trim()) {
        res.status(400).json({ error: 'Please enter a research question.' });
        return;
      }

      const papers = getPapers(true);
      if (papers.length === 0) {
        res.status(400).json({
          error: 'Upload at least one paper before asking questions.',
        });
        return;
      }

      const queryEmbedding = await embedQuery(question.trim());
      const hits = searchVectors(queryEmbedding, {
        paperIds,
        folderId: folderId ?? undefined,
        tag,
        topK: Math.min(Math.max(Number(topK) || 8, 2), 16),
        minScore: 0.1,
      });

      const history = getChatHistory().map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const answer = await answerGroundedQuestion(
        question.trim(),
        hits,
        history
      );

      const citations: RagCitation[] = hits.map((h, idx) => ({
        index: idx + 1,
        chunkId: h.chunkId,
        paperId: h.paperId,
        paperTitle: h.paperTitle,
        authors: h.authors,
        year: h.year,
        pageNumber: h.pageNumber,
        sectionTitle: h.sectionTitle,
        excerpt: h.text,
        score: h.score,
      }));

      const now = new Date().toISOString();
      const userMsg: RagMessage = {
        id: `msg-${crypto.randomUUID().slice(0, 8)}`,
        role: 'user',
        content: question.trim(),
        createdAt: now,
      };
      const assistantMsg: RagMessage = {
        id: `msg-${crypto.randomUUID().slice(0, 8)}`,
        role: 'assistant',
        content: answer,
        citations,
        createdAt: new Date().toISOString(),
      };

      appendChatMessages([userMsg, assistantMsg]);

      res.json({ userMessage: userMsg, assistantMessage: assistantMsg });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to answer your question right now.';
      res.status(500).json({ error: message });
    }
  });

  app.delete('/api/rag/history', (_req, res) => {
    clearChatHistory();
    res.json({ cleared: true });
  });

  app.post('/api/compare', async (req, res) => {
    try {
      const { paperIds, focusQuestion } = req.body as {
        paperIds?: string[];
        focusQuestion?: string;
      };

      if (!Array.isArray(paperIds) || paperIds.length < 2) {
        res.status(400).json({
          error: 'Select at least 2 papers to compare.',
        });
        return;
      }

      const papers = paperIds
        .slice(0, 6)
        .map((id) => getPaperById(id))
        .filter((p): p is Paper => Boolean(p));

      if (papers.length < 2) {
        res.status(404).json({ error: 'Selected papers could not be found.' });
        return;
      }

      const queryText =
        focusQuestion?.trim() ||
        'methodology datasets experimental results evaluation metrics limitations';
      const queryVec = await embedQuery(queryText);
      const evidenceHits = searchVectors(queryVec, {
        paperIds: papers.map((p) => p.id),
        topK: 12,
        minScore: 0.05,
      });

      const result = await compareResearchStudies(
        papers,
        focusQuestion?.trim() || '',
        evidenceHits
      );

      const saved = {
        ...result,
        id: `comp-${crypto.randomUUID().slice(0, 8)}`,
        createdAt: new Date().toISOString(),
      };
      addComparison(saved);

      res.json({ comparison: saved });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to compare these studies right now.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/reviews', async (req, res) => {
    try {
      const { topic, paperIds, style } = req.body as {
        topic?: string;
        paperIds?: string[];
        style?: 'thematic' | 'chronological' | 'methodological';
      };

      if (!topic || typeof topic !== 'string' || !topic.trim()) {
        res.status(400).json({ error: 'Literature review topic is required.' });
        return;
      }

      const targetPapers =
        Array.isArray(paperIds) && paperIds.length > 0
          ? paperIds
              .map((id) => getPaperById(id))
              .filter((p): p is Paper => Boolean(p))
          : getPapers(false);

      if (targetPapers.length === 0) {
        res.status(400).json({
          error: 'Select or upload at least one paper to synthesize a review.',
        });
        return;
      }

      const queryVec = await embedQuery(topic.trim());
      const evidenceHits = searchVectors(queryVec, {
        paperIds: targetPapers.map((p) => p.id),
        topK: 15,
        minScore: 0.05,
      });

      const reviewStyle =
        style && ['thematic', 'chronological', 'methodological'].includes(style)
          ? style
          : 'thematic';

      const generated = await generateLiteratureReviewContent(
        topic.trim(),
        targetPapers,
        evidenceHits,
        reviewStyle
      );

      const references = targetPapers.map(
        (p, idx) => `[${idx + 1}] ${buildCitationBundle(p).apa}`
      );
      const bibtex = targetPapers
        .map((p) => buildCitationBundle(p).bibtex)
        .join('\n\n');

      const doc = {
        id: `doc-${crypto.randomUUID().slice(0, 8)}`,
        type: 'literature-review' as const,
        title: generated.title,
        topic: topic.trim(),
        paperIds: targetPapers.map((p) => p.id),
        contentMarkdown: generated.contentMarkdown,
        references,
        bibtex,
        createdAt: new Date().toISOString(),
      };

      addSavedDoc(doc);
      res.json({ document: doc });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to generate literature review.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/reports', async (req, res) => {
    try {
      const { title, objective, paperIds, citationFormat } = req.body as {
        title?: string;
        objective?: string;
        paperIds?: string[];
        citationFormat?: 'mla9' | 'mla8';
      };

      if (!title || typeof title !== 'string' || !title.trim()) {
        res.status(400).json({ error: 'Report title is required.' });
        return;
      }

      const targetPapers =
        Array.isArray(paperIds) && paperIds.length > 0
          ? paperIds
              .map((id) => getPaperById(id))
              .filter((p): p is Paper => Boolean(p))
          : getPapers(false);

      if (targetPapers.length === 0) {
        res.status(400).json({
          error: 'Select at least one paper to compile a research report.',
        });
        return;
      }

      const cleanObjective =
        objective?.trim() || `Comprehensive synthesis of ${title.trim()}`;
      const queryVec = await embedQuery(`${title.trim()} ${cleanObjective}`);
      const evidenceHits = searchVectors(queryVec, {
        paperIds: targetPapers.map((p) => p.id),
        topK: 15,
        minScore: 0.05,
      });

      const contentMarkdown = await generateResearchReportContent(
        title.trim(),
        cleanObjective,
        targetPapers,
        evidenceHits
      );

      const selectedFormat: 'mla9' | 'mla8' =
        citationFormat === 'mla8' ? 'mla8' : 'mla9';
      const sortedPapers = sortPapersByAuthorLastName(targetPapers);
      const references = sortedPapers.map(
        (p) => buildCitationBundle(p)[selectedFormat]
      );
      const bibtex = sortedPapers
        .map((p) => buildCitationBundle(p).bibtex)
        .join('\n\n');

      const doc = {
        id: `doc-${crypto.randomUUID().slice(0, 8)}`,
        type: 'research-report' as const,
        title: title.trim(),
        topic: cleanObjective,
        paperIds: sortedPapers.map((p) => p.id),
        contentMarkdown,
        references,
        citationFormat: selectedFormat,
        bibtex,
        createdAt: new Date().toISOString(),
      };

      addSavedDoc(doc);
      res.json({ document: doc });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to compile research report.';
      res.status(500).json({ error: message });
    }
  });

  app.delete('/api/saved-docs/:id', (req, res) => {
    const ok = deleteSavedDoc(req.params.id);
    if (!ok) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }
    res.json({ deleted: true });
  });

  app.post('/api/grammar/check', async (req, res) => {
    try {
      const { text, mode } = req.body as {
        text?: string;
        mode?: GrammarStyleMode;
      };
      if (!text || typeof text !== 'string' || text.trim().length < 3) {
        res.status(400).json({
          error: 'Please enter or dictate at least a short phrase to review.',
        });
        return;
      }
      if (text.length > 25000) {
        res.status(400).json({
          error: 'Draft exceeds 25,000 characters. Please check in smaller sections.',
        });
        return;
      }
      const validMode: GrammarStyleMode =
        mode && ['academic', 'proofread', 'clarity', 'concise'].includes(mode)
          ? mode
          : 'academic';
      const result = await editGrammarAndStyle(text, validMode);
      res.json({ result });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to check grammar right now.';
      res.status(500).json({ error: message });
    }
  });

  app.post(
    '/api/grammar/transcribe',
    upload.single('audio'),
    async (req, res) => {
      try {
        const file = req.file;
        if (!file || !file.buffer || file.buffer.length === 0) {
          res.status(400).json({ error: 'No audio recording was received.' });
          return;
        }
        const transcript = await transcribeSpokenAudio(
          file.buffer,
          file.mimetype || 'audio/webm'
        );
        res.json({ transcript });
      } catch (err: unknown) {
        const message =
          err instanceof Error
            ? err.message
            : 'Unable to transcribe spoken audio.';
        res.status(500).json({ error: message });
      }
    }
  );

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        ws: { server: httpServer },
        hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.resolve(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`ScholarIQ server listening on port ${PORT}`);
  });
}

startServer();
