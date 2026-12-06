import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import type {
  CitationBundle,
  Folder,
  Paper,
  PaperChunk,
  RagMessage,
  SavedDocument,
  StudyComparisonResult,
  VectorSearchHit,
} from '../src/types.ts';

interface DatabaseState {
  papers: Paper[];
  chunks: PaperChunk[];
  folders: Folder[];
  savedDocs: SavedDocument[];
  comparisons: StudyComparisonResult[];
  chatHistory: RagMessage[];
}

const DATA_DIR = path.resolve(process.cwd(), 'data');
const DB_PATH = path.resolve(DATA_DIR, 'researchmate-db.json');

function ensureDataDir(): void {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
}

const LEGACY_DEFAULT_FOLDER_IDS = new Set([
  'folder-lit-core',
  'folder-methods',
]);

function loadState(): DatabaseState {
  ensureDataDir();
  if (!fs.existsSync(DB_PATH)) {
    const initial: DatabaseState = {
      papers: [],
      chunks: [],
      folders: [],
      savedDocs: [],
      comparisons: [],
      chatHistory: [],
    };
    saveState(initial);
    return initial;
  }

  try {
    const raw = fs.readFileSync(DB_PATH, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<DatabaseState>;
    const rawFolders = parsed.folders ?? [];
    const filteredFolders = rawFolders.filter(
      (f) => !LEGACY_DEFAULT_FOLDER_IDS.has(f.id)
    );
    const removedDefaults = filteredFolders.length !== rawFolders.length;
    const papers = (parsed.papers ?? []).map((p) => {
      const resetFolder =
        p.folderId && LEGACY_DEFAULT_FOLDER_IDS.has(p.folderId)
          ? null
          : p.folderId;
      const summary = {
        ...p.summary,
        keyTerms: Array.isArray(p.summary?.keyTerms) ? p.summary.keyTerms : [],
      };
      return {
        ...p,
        folderId: resetFolder,
        summary,
      };
    });

    const state: DatabaseState = {
      papers,
      chunks: parsed.chunks ?? [],
      folders: filteredFolders,
      savedDocs: parsed.savedDocs ?? [],
      comparisons: parsed.comparisons ?? [],
      chatHistory: parsed.chatHistory ?? [],
    };
    if (removedDefaults) {
      saveState(state);
    }
    return state;
  } catch {
    return {
      papers: [],
      chunks: [],
      folders: [],
      savedDocs: [],
      comparisons: [],
      chatHistory: [],
    };
  }
}

function saveState(state: DatabaseState): void {
  ensureDataDir();
  const tmpPath = path.resolve(
    DATA_DIR,
    `researchmate-db.${crypto.randomUUID()}.tmp`
  );
  fs.writeFileSync(tmpPath, JSON.stringify(state), 'utf-8');
  fs.renameSync(tmpPath, DB_PATH);
}

let db: DatabaseState = loadState();

export function getPapers(omitFullText = true): Paper[] {
  return db.papers.map((p) => {
    if (!omitFullText) return p;
    const { fullText: _ft, ...rest } = p;
    return rest;
  });
}

export function getPaperById(id: string): Paper | undefined {
  return db.papers.find((p) => p.id === id);
}

export function getChunksByPaperId(paperId: string): PaperChunk[] {
  return db.chunks
    .filter((c) => c.paperId === paperId)
    .sort((a, b) => a.chunkIndex - b.chunkIndex);
}

export function addPaperWithChunks(paper: Paper, chunks: PaperChunk[]): void {
  db.papers.unshift(paper);
  db.chunks.push(...chunks);
  saveState(db);
}

export function updatePaper(
  paperId: string,
  updates: Partial<Pick<Paper, 'folderId' | 'tags' | 'title' | 'authors' | 'year' | 'venue' | 'doi'>>
): Paper | undefined {
  const idx = db.papers.findIndex((p) => p.id === paperId);
  if (idx === -1) return undefined;
  db.papers[idx] = { ...db.papers[idx], ...updates };
  saveState(db);
  return db.papers[idx];
}

export function deletePaper(paperId: string): boolean {
  const before = db.papers.length;
  db.papers = db.papers.filter((p) => p.id !== paperId);
  db.chunks = db.chunks.filter((c) => c.paperId !== paperId);
  if (db.papers.length !== before) {
    saveState(db);
    return true;
  }
  return false;
}

export function getFolders(): Folder[] {
  return db.folders;
}

export function createFolder(name: string, description?: string): Folder {
  const folder: Folder = {
    id: `folder-${crypto.randomUUID().slice(0, 8)}`,
    name: name.trim(),
    description: description?.trim() || '',
    createdAt: new Date().toISOString(),
  };
  db.folders.push(folder);
  saveState(db);
  return folder;
}

export function renameFolder(id: string, name: string): Folder | undefined {
  const folder = db.folders.find((f) => f.id === id);
  if (!folder) return undefined;
  folder.name = name.trim();
  saveState(db);
  return folder;
}

export function deleteFolder(id: string): boolean {
  const before = db.folders.length;
  db.folders = db.folders.filter((f) => f.id !== id);
  db.papers = db.papers.map((p) =>
    p.folderId === id ? { ...p, folderId: null } : p
  );
  if (db.folders.length !== before) {
    saveState(db);
    return true;
  }
  return false;
}

export function getSavedDocs(): SavedDocument[] {
  return db.savedDocs;
}

export function addSavedDoc(doc: SavedDocument): void {
  db.savedDocs.unshift(doc);
  saveState(db);
}

export function deleteSavedDoc(id: string): boolean {
  const before = db.savedDocs.length;
  db.savedDocs = db.savedDocs.filter((d) => d.id !== id);
  if (db.savedDocs.length !== before) {
    saveState(db);
    return true;
  }
  return false;
}

export function getComparisons(): StudyComparisonResult[] {
  return db.comparisons;
}

export function addComparison(comp: StudyComparisonResult): void {
  db.comparisons.unshift(comp);
  saveState(db);
}

export function getChatHistory(): RagMessage[] {
  return db.chatHistory;
}

export function appendChatMessages(messages: RagMessage[]): void {
  db.chatHistory.push(...messages);
  if (db.chatHistory.length > 100) {
    db.chatHistory = db.chatHistory.slice(-100);
  }
  saveState(db);
}

export function clearChatHistory(): void {
  db.chatHistory = [];
  saveState(db);
}

// --- Chunking & Section Detection ---

const SECTION_REGEX =
  /^(?:(?:\d+(?:\.\d+)*\.?\s+)?(?:abstract|introduction|background|related\s+work|literature\s+review|methods?|methodology|materials?\s+and\s+methods?|experimental\s+setup|experiments?|results?|evaluation|discussion|limitations?|conclusion|conclusions|future\s+work|references|acknowledg(?:e)?ments?))\b/i;

export interface RawChunk {
  chunkIndex: number;
  pageNumber: number;
  sectionTitle: string;
  text: string;
}

export function chunkPages(
  pages: string[],
  targetChars = 950,
  overlapChars = 180
): RawChunk[] {
  const chunks: RawChunk[] = [];
  let currentSection = 'Document Body';
  let chunkIndex = 0;

  for (let pIdx = 0; pIdx < pages.length; pIdx++) {
    const pageNumber = pIdx + 1;
    const rawPage = pages[pIdx].replace(/\r\n/g, '\n').trim();
    if (!rawPage) continue;

    const lines = rawPage.split('\n');
    const paragraphs: string[] = [];
    let buffer = '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        if (buffer) {
          paragraphs.push(buffer.trim());
          buffer = '';
        }
        continue;
      }

      if (trimmed.length < 90 && SECTION_REGEX.test(trimmed)) {
        if (buffer) {
          paragraphs.push(buffer.trim());
          buffer = '';
        }
        currentSection = trimmed.replace(/\s+/g, ' ');
        paragraphs.push(trimmed);
      } else {
        buffer += (buffer ? ' ' : '') + trimmed;
      }
    }
    if (buffer) {
      paragraphs.push(buffer.trim());
    }

    let currentChunk = '';
    for (const para of paragraphs) {
      if (para.length < 90 && SECTION_REGEX.test(para)) {
        currentSection = para.replace(/\s+/g, ' ');
      }

      if (currentChunk.length + para.length + 1 <= targetChars) {
        currentChunk += (currentChunk ? '\n\n' : '') + para;
      } else {
        if (currentChunk.trim().length > 40) {
          chunks.push({
            chunkIndex: chunkIndex++,
            pageNumber,
            sectionTitle: currentSection,
            text: currentChunk.trim(),
          });
        }

        if (para.length > targetChars) {
          // Split long paragraph into overlapping windows
          let start = 0;
          while (start < para.length) {
            const end = Math.min(start + targetChars, para.length);
            const slice = para.slice(start, end).trim();
            if (slice.length > 40) {
              chunks.push({
                chunkIndex: chunkIndex++,
                pageNumber,
                sectionTitle: currentSection,
                text: slice,
              });
            }
            if (end >= para.length) break;
            start = Math.max(start + targetChars - overlapChars, start + 1);
          }
          currentChunk = '';
        } else {
          const tail = currentChunk.slice(-overlapChars).trim();
          currentChunk = tail ? `${tail}\n\n${para}` : para;
        }
      }
    }

    if (currentChunk.trim().length > 40) {
      chunks.push({
        chunkIndex: chunkIndex++,
        pageNumber,
        sectionTitle: currentSection,
        text: currentChunk.trim(),
      });
    }
  }

  return chunks;
}

// --- Vector Cosine Similarity Search ---

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length === 0 || b.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export interface VectorSearchOptions {
  paperIds?: string[];
  folderId?: string | null;
  tag?: string;
  topK?: number;
  minScore?: number;
}

export function searchVectors(
  queryEmbedding: number[],
  options: VectorSearchOptions = {}
): VectorSearchHit[] {
  const { paperIds, folderId, tag, topK = 8, minScore = 0.15 } = options;

  const allowedPaperIds = new Set<string>();
  const paperMap = new Map<string, Paper>();

  for (const p of db.papers) {
    paperMap.set(p.id, p);
    if (paperIds && paperIds.length > 0 && !paperIds.includes(p.id)) {
      continue;
    }
    if (folderId !== undefined && folderId !== null && p.folderId !== folderId) {
      continue;
    }
    if (tag && !p.tags.some((t) => t.toLowerCase() === tag.toLowerCase())) {
      continue;
    }
    allowedPaperIds.add(p.id);
  }

  const scored: VectorSearchHit[] = [];

  for (const chunk of db.chunks) {
    if (!allowedPaperIds.has(chunk.paperId)) continue;
    const score = cosineSimilarity(queryEmbedding, chunk.embedding);
    if (score < minScore) continue;
    const paper = paperMap.get(chunk.paperId);
    if (!paper) continue;

    scored.push({
      chunkId: chunk.id,
      paperId: paper.id,
      paperTitle: paper.title,
      authors: paper.authors,
      year: paper.year,
      pageNumber: chunk.pageNumber,
      sectionTitle: chunk.sectionTitle,
      text: chunk.text,
      score,
    });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

export {
  buildCitationBundle,
  formatPaperCitation,
  sortPapersByAuthorLastName,
} from '../src/utils/citations.ts';
