import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type {
  GrammarCheckResult,
  GrammarStyleMode,
  Paper,
  PaperSummary,
  StudyComparisonResult,
  VectorSearchHit,
} from '../src/types.ts';

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Add it in Settings > Secrets to enable AI synthesis and embeddings.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function withRetry<T>(fn: () => Promise<T>, maxAttempts = 3): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient =
        msg.includes('429') ||
        msg.includes('503') ||
        msg.includes('UNAVAILABLE') ||
        msg.includes('ECONNRESET');
      if (!isTransient || attempt === maxAttempts) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 600 * Math.pow(2, attempt - 1)));
    }
  }
  throw lastError;
}

export async function embedTexts(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];
  const ai = getAiClient();
  const batchSize = 16;
  const allVectors: number[][] = [];

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    // Pass explicit Content objects so multimodal embedding models keep each
    // passage separate instead of merging a string array into one Content.
    const response = await withRetry(() =>
      ai.models.embedContent({
        model: 'gemini-embedding-2',
        contents: batch.map((text) => ({
          role: 'user',
          parts: [{ text }],
        })),
      })
    );
    const embeddings = response.embeddings ?? [];

    if (embeddings.length === batch.length) {
      for (let j = 0; j < batch.length; j++) {
        const vec = embeddings[j]?.values ?? [];
        if (vec.length === 0) {
          throw new Error(
            'Could not process one of the document passages. Please try uploading again.'
          );
        }
        allVectors.push(vec);
      }
    } else {
      for (const text of batch) {
        const singleResp = await withRetry(() =>
          ai.models.embedContent({
            model: 'gemini-embedding-2',
            contents: text,
          })
        );
        const vec = singleResp.embeddings?.[0]?.values ?? [];
        if (vec.length === 0) {
          throw new Error(
            'Could not process one of the document passages. Please try uploading again.'
          );
        }
        allVectors.push(vec);
      }
    }
  }

  return allVectors;
}

export async function embedQuery(query: string): Promise<number[]> {
  const trimmed = query.trim();
  if (!trimmed) {
    throw new Error('Please enter a non-empty search query.');
  }
  const [vector] = await embedTexts([trimmed]);
  return vector;
}

export async function extractTextFromPdfWithGemini(
  pdfBuffer: Buffer
): Promise<string[]> {
  const ai = getAiClient();
  const base64Data = pdfBuffer.toString('base64');

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: 'application/pdf',
              data: base64Data,
            },
          },
          {
            text: 'Extract the complete text of this academic document faithfully page by page. Return JSON with a "pages" array where each item is the full text of one page in order.',
          },
        ],
      },
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            pages: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
          },
          required: ['pages'],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? '{"pages":[]}').trim()) as {
    pages?: string[];
  };
  return (parsed.pages ?? []).filter((p) => p.trim().length > 0);
}

export interface ExtractedPaperAnalysis {
  title: string;
  authors: string[];
  year: string;
  venue: string;
  doi: string;
  abstract: string;
  suggestedTags: string[];
  summary: PaperSummary;
}

export async function analyzePaperContent(
  fullText: string,
  fallbackFileName: string
): Promise<ExtractedPaperAnalysis> {
  const ai = getAiClient();
  const truncatedText =
    fullText.length > 90000
      ? `${fullText.slice(0, 60000)}\n\n[...MIDDLE SECTIONS OMITTED FOR LENGTH...]\n\n${fullText.slice(-28000)}`
      : fullText;

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Analyze the following academic paper or research document and extract structured bibliographic metadata, a rigorous executive summary, detailed methodology, 5 to 10 essential key terms with concise definitions grounded in the document, limitations, and future research directions.\n\nFilename hint: ${fallbackFileName}\n\nDocument text:\n${truncatedText}`,
      config: {
        systemInstruction:
          'You are an expert academic research analyst. Ground every extracted field strictly in the provided text. If metadata like DOI or venue is absent, return an empty string for DOI or "Working Paper / Preprint" for venue. Extract concrete metrics, datasets, sample sizes, methods, and key academic terms with crisp definitions whenever mentioned.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            title: { type: Type.STRING },
            authors: { type: Type.ARRAY, items: { type: Type.STRING } },
            year: { type: Type.STRING },
            venue: { type: Type.STRING },
            doi: { type: Type.STRING },
            abstract: { type: Type.STRING },
            suggestedTags: { type: Type.ARRAY, items: { type: Type.STRING } },
            summary: {
              type: Type.OBJECT,
              properties: {
                tldr: { type: Type.STRING },
                researchQuestion: { type: Type.STRING },
                executiveSummary: { type: Type.STRING },
                methodology: {
                  type: Type.OBJECT,
                  properties: {
                    studyDesign: { type: Type.STRING },
                    datasetOrSample: { type: Type.STRING },
                    analyticalApproach: { type: Type.STRING },
                    evaluationMetrics: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                  },
                  required: [
                    'studyDesign',
                    'datasetOrSample',
                    'analyticalApproach',
                    'evaluationMetrics',
                  ],
                },
                keyTerms: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      term: { type: Type.STRING },
                      definition: { type: Type.STRING },
                    },
                    required: ['term', 'definition'],
                  },
                },
                limitations: { type: Type.ARRAY, items: { type: Type.STRING } },
                futureWork: { type: Type.ARRAY, items: { type: Type.STRING } },
              },
              required: [
                'tldr',
                'researchQuestion',
                'executiveSummary',
                'methodology',
                'keyTerms',
                'limitations',
                'futureWork',
              ],
            },
          },
          required: [
            'title',
            'authors',
            'year',
            'venue',
            'doi',
            'abstract',
            'suggestedTags',
            'summary',
          ],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? '{}').trim()) as ExtractedPaperAnalysis;
  return {
    title: parsed.title?.trim() || fallbackFileName.replace(/\.[^.]+$/, ''),
    authors: parsed.authors?.length ? parsed.authors : ['Unknown Author'],
    year: parsed.year?.trim() || String(new Date().getFullYear()),
    venue: parsed.venue?.trim() || 'Preprint',
    doi: parsed.doi?.trim() || '',
    abstract: parsed.abstract?.trim() || '',
    suggestedTags: (parsed.suggestedTags ?? []).slice(0, 5),
    summary: {
      ...parsed.summary,
      keyTerms: Array.isArray(parsed.summary?.keyTerms)
        ? parsed.summary.keyTerms.filter(
            (kt) => kt && kt.term?.trim() && kt.definition?.trim()
          )
        : [],
    },
  };
}

export async function generateCustomPaperSynthesis(
  paper: Paper,
  mode: 'technical' | 'plain-language' | 'critique',
  relevantChunks: VectorSearchHit[]
): Promise<string> {
  const ai = getAiClient();
  const modePrompt =
    mode === 'technical'
      ? 'Write a rigorous technical deep-dive covering formal problem formulation, architectural/experimental mechanics, hyperparameters or statistical tests, and ablation results.'
      : mode === 'plain-language'
        ? 'Write an accessible, crystal-clear executive briefing for an interdisciplinary researcher explaining why this work matters, how it works intuitively, and what changed empirically.'
        : 'Write a peer-review style methodological critique examining internal/external validity, baseline fairness, confounding variables, reproducibility gaps, and potential extensions.';

  const contextBlock = relevantChunks
    .map(
      (c, idx) =>
        `[Excerpt ${idx + 1} | p. ${c.pageNumber} | ${c.sectionTitle}]\n${c.text}`
    )
    .join('\n\n');

  const sourceText =
    contextBlock ||
    (paper.fullText ? paper.fullText.slice(0, 45000) : paper.summary.executiveSummary);

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Paper Title: ${paper.title}\nAuthors: ${paper.authors.join(', ')} (${paper.year})\n\nTask: ${modePrompt}\n\nGrounded Excerpts:\n${sourceText}`,
      config: {
        systemInstruction:
          'You are an academic research synthesizer. Produce clean, well-structured Markdown prose without inventing unverified numbers. Cite page numbers like (p. 4) when referencing excerpts.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
      },
    })
  );

  return response.text?.trim() || 'Unable to generate synthesis.';
}

export async function answerGroundedQuestion(
  question: string,
  hits: VectorSearchHit[],
  conversationHistory: Array<{ role: 'user' | 'assistant'; content: string }>
): Promise<string> {
  const ai = getAiClient();

  const sourceContext = hits
    .map(
      (hit, idx) =>
        `[Source ${idx + 1}] Title: "${hit.paperTitle}" | Authors: ${hit.authors.join(', ')} (${hit.year}) | Page: ${hit.pageNumber} | Section: ${hit.sectionTitle} | Similarity: ${hit.score.toFixed(3)}\nContent: ${hit.text}`
    )
    .join('\n\n---\n\n');

  const historyText = conversationHistory
    .slice(-6)
    .map((m) => `${m.role === 'user' ? 'Researcher' : 'ScholarIQ'}: ${m.content}`)
    .join('\n\n');

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `${historyText ? `Prior Conversation:\n${historyText}\n\n` : ''}Retrieved Document Chunks (via Vector Search):\n${sourceContext}\n\nResearcher Question: ${question}`,
      config: {
        systemInstruction:
          'You are ScholarIQ, a document-grounded academic research assistant. Answer the researcher question ONLY using the provided Retrieved Document Chunks. Cite specific sources inline using bracketed numbers like [1], [2] corresponding to [Source 1], [Source 2]. If multiple sources agree or disagree, compare them explicitly. If the retrieved excerpts do not contain sufficient evidence to answer part of the question, state clearly what is missing from the indexed corpus. Format cleanly in Markdown.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
      },
    })
  );

  return (
    response.text?.trim() ||
    'No grounded answer could be generated from the retrieved sources.'
  );
}

export async function compareResearchStudies(
  papers: Paper[],
  focusQuestion: string,
  evidenceHits: VectorSearchHit[]
): Promise<Omit<StudyComparisonResult, 'id' | 'createdAt'>> {
  const ai = getAiClient();

  const paperSummaries = papers
    .map((p) => {
      const terms = (p.summary.keyTerms ?? [])
        .map((kt) => `${kt.term}: ${kt.definition}`)
        .join('; ');
      return `PAPER ID: ${p.id}\nTitle: ${p.title}\nAuthors/Year: ${p.authors.join(', ')} (${p.year})\nVenue: ${p.venue}\nResearch Question: ${p.summary.researchQuestion}\nExecutive Summary: ${p.summary.executiveSummary}\nStudy Design: ${p.summary.methodology.studyDesign}\nDataset/Sample: ${p.summary.methodology.datasetOrSample}\nAnalytical Approach: ${p.summary.methodology.analyticalApproach}\nKey Terms: ${terms || 'None listed'}\nLimitations: ${p.summary.limitations.join('; ')}`;
    })
    .join('\n\n====================\n\n');

  const evidenceContext = evidenceHits
    .map(
      (h, idx) =>
        `[Evidence ${idx + 1} from "${h.paperTitle}", p. ${h.pageNumber}]: ${h.text}`
    )
    .join('\n\n');

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Compare the following ${papers.length} research studies${focusQuestion ? ` with particular attention to: "${focusQuestion}"` : ''}.\n\nStructured Study Profiles:\n${paperSummaries}\n\nAdditional Vector-Retrieved Passages:\n${evidenceContext}`,
      config: {
        systemInstruction:
          'You are a senior meta-analyst comparing academic studies. Produce an accurate, non-speculative comparative matrix and synthesis grounded in the provided study summaries and retrieved passages.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            title: { type: Type.STRING },
            matrix: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  paperId: { type: Type.STRING },
                  paperTitle: { type: Type.STRING },
                  authorsYear: { type: Type.STRING },
                  objective: { type: Type.STRING },
                  methodology: { type: Type.STRING },
                  datasetOrSample: { type: Type.STRING },
                  keyResults: { type: Type.STRING },
                  limitations: { type: Type.STRING },
                },
                required: [
                  'paperId',
                  'paperTitle',
                  'authorsYear',
                  'objective',
                  'methodology',
                  'datasetOrSample',
                  'keyResults',
                  'limitations',
                ],
              },
            },
            convergentFindings: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            contradictionsAndGaps: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            synthesisNarrative: { type: Type.STRING },
          },
          required: [
            'title',
            'matrix',
            'convergentFindings',
            'contradictionsAndGaps',
            'synthesisNarrative',
          ],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? '{}').trim()) as {
    title: string;
    matrix: StudyComparisonResult['matrix'];
    convergentFindings: string[];
    contradictionsAndGaps: string[];
    synthesisNarrative: string;
  };

  return {
    title: parsed.title || 'Comparative Study Matrix',
    focusQuestion: focusQuestion || 'Cross-study methodological and empirical comparison',
    paperIds: papers.map((p) => p.id),
    matrix: parsed.matrix ?? [],
    convergentFindings: parsed.convergentFindings ?? [],
    contradictionsAndGaps: parsed.contradictionsAndGaps ?? [],
    synthesisNarrative: parsed.synthesisNarrative ?? '',
  };
}

export async function generateLiteratureReviewContent(
  topic: string,
  papers: Paper[],
  evidenceHits: VectorSearchHit[],
  style: 'thematic' | 'chronological' | 'methodological'
): Promise<{ title: string; contentMarkdown: string }> {
  const ai = getAiClient();

  const paperDossiers = papers
    .map((p, i) => {
      const terms = (p.summary.keyTerms ?? [])
        .map((kt) => `${kt.term}: ${kt.definition}`)
        .join(' | ');
      return `[${i + 1}] ${p.authors.join(', ')} (${p.year}). "${p.title}". ${p.venue}.\n- Research Question: ${p.summary.researchQuestion}\n- Executive Summary: ${p.summary.executiveSummary}\n- Methodology: ${p.summary.methodology.studyDesign}; ${p.summary.methodology.analyticalApproach}\n- Dataset/Sample: ${p.summary.methodology.datasetOrSample}\n- Key Terms: ${terms || 'None listed'}\n- Limitations: ${p.summary.limitations.join(' | ')}`;
    })
    .join('\n\n');

  const retrievedEvidence = evidenceHits
    .map(
      (h) =>
        `[Excerpt from "${h.paperTitle}" (${h.year}), p. ${h.pageNumber}]: ${h.text}`
    )
    .join('\n\n');

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Topic / Research Scope: ${topic}\nOrganization Style: ${style} synthesis\n\nIndexed Papers (${papers.length}):\n${paperDossiers}\n\nVector-Retrieved Evidence Excerpts:\n${retrievedEvidence}`,
      config: {
        systemInstruction:
          'You are an academic scholar writing a publication-ready literature review. Do NOT summarize papers one by one in isolation—synthesize across studies around themes, methodological shifts, empirical agreements, and unresolved tensions. Cite authors and years inline (e.g., (Vaswani et al., 2017)) and use [1], [2] markers matching the Indexed Papers list. Include sections: Abstract/Scope, Thematic or Methodological Synthesis (with 2-4 subheadings), Critical Appraisal & Research Gaps, and Conclusion. Return JSON with "title" and "contentMarkdown".',
        thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            title: { type: Type.STRING },
            contentMarkdown: { type: Type.STRING },
          },
          required: ['title', 'contentMarkdown'],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? '{}').trim()) as {
    title?: string;
    contentMarkdown?: string;
  };
  return {
    title: parsed.title?.trim() || `Literature Review: ${topic}`,
    contentMarkdown: parsed.contentMarkdown?.trim() || '',
  };
}

export async function generateResearchReportContent(
  reportTitle: string,
  objective: string,
  papers: Paper[],
  evidenceHits: VectorSearchHit[]
): Promise<string> {
  const ai = getAiClient();

  const paperDossiers = papers
    .map((p, i) => {
      const terms = (p.summary.keyTerms ?? [])
        .map((kt) => `${kt.term}: ${kt.definition}`)
        .join('; ');
      return `[${i + 1}] ${p.authors.join(', ')} (${p.year}) — "${p.title}" (${p.venue})\nSummary: ${p.summary.executiveSummary}\nMethodology: ${p.summary.methodology.studyDesign} | ${p.summary.methodology.datasetOrSample} | ${p.summary.methodology.analyticalApproach}\nKey Terms: ${terms || 'None listed'}\nLimitations: ${p.summary.limitations.join('; ')}`;
    })
    .join('\n\n');

  const retrievedEvidence = evidenceHits
    .map(
      (h) =>
        `[Passage from "${h.paperTitle}", p. ${h.pageNumber}]: ${h.text}`
    )
    .join('\n\n');

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Report Title: ${reportTitle}\nResearch Objective: ${objective}\n\nSource Papers:\n${paperDossiers}\n\nSupporting Vector-Retrieved Passages:\n${retrievedEvidence}`,
      config: {
        systemInstruction:
          'You are compiling an institutional research report. Write clean, authoritative Markdown with clear headings: Executive Brief, Background & Corpus Scope, Comparative Methodology Analysis, Empirical Evidence Synthesis, Limitations & Risk Assessment, and Strategic Recommendations for Future Research. Use inline citations like [1], [2] and author-year references grounded strictly in the provided papers.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH },
      },
    })
  );

  return response.text?.trim() || '';
}

export async function transcribeSpokenAudio(
  audioBuffer: Buffer,
  mimeType: string
): Promise<string> {
  const ai = getAiClient();
  const base64Audio = audioBuffer.toString('base64');
  const cleanMime = mimeType.split(';')[0].trim() || 'audio/webm';

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-3.5-transcribe',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: cleanMime,
              data: base64Audio,
            },
          },
          {
            text: 'Transcribe the spoken speech accurately into clean, naturally punctuated sentences. Return only the transcribed words without extra commentary. If no speech is audible, return an empty string.',
          },
        ],
      },
    })
  );

  return (response.text ?? '').trim();
}

export async function editGrammarAndStyle(
  text: string,
  mode: GrammarStyleMode
): Promise<GrammarCheckResult> {
  const ai = getAiClient();

  const modeInstructions: Record<GrammarStyleMode, string> = {
    academic:
      'Correct all grammar, spelling, and punctuation errors, and refine phrasing for formal, objective academic writing suitable for university coursework or journal submission.',
    proofread:
      'Correct strict grammar, spelling, verb tense, subject-verb agreement, and punctuation errors while preserving the author’s exact voice, word choices, and sentence structure as closely as possible.',
    clarity:
      'Fix all grammar and punctuation issues while improving sentence flow, eliminating run-on or ambiguous clauses, and strengthening transitions between ideas.',
    concise:
      'Fix all grammar and punctuation issues while tightening wordy or redundant phrases into crisp, direct academic prose without losing any factual meaning.',
  };

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Editing mode: ${mode}\nGoal: ${modeInstructions[mode]}\n\nDraft text to review:\n${text}`,
      config: {
        systemInstruction:
          'You are a meticulous academic writing coach and copyeditor. Review the submitted text (which may come from typed notes or voice dictation). Return JSON with: "correctedText" (the complete revised text), "summaryNote" (1-2 concise sentences summarizing key improvements or confirming the text is already clean), "readabilityScore" (an integer 0-100 reflecting clarity and polish of the original input), and "suggestions" (up to 15 concrete edits, each with "original" exact substring from the input text, "replacement", "category" one of "grammar"|"spelling"|"punctuation"|"clarity"|"academic-tone", and a brief "explanation"). Do not invent facts or change citations.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            correctedText: { type: Type.STRING },
            summaryNote: { type: Type.STRING },
            readabilityScore: { type: Type.INTEGER },
            suggestions: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  original: { type: Type.STRING },
                  replacement: { type: Type.STRING },
                  category: { type: Type.STRING },
                  explanation: { type: Type.STRING },
                },
                required: ['original', 'replacement', 'category', 'explanation'],
              },
            },
          },
          required: [
            'correctedText',
            'summaryNote',
            'readabilityScore',
            'suggestions',
          ],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? '{}').trim()) as {
    correctedText?: string;
    summaryNote?: string;
    readabilityScore?: number;
    suggestions?: Array<{
      original?: string;
      replacement?: string;
      category?: string;
      explanation?: string;
    }>;
  };

  const allowedCategories = new Set([
    'grammar',
    'spelling',
    'punctuation',
    'clarity',
    'academic-tone',
  ]);

  const suggestions = (parsed.suggestions ?? [])
    .filter(
      (s) =>
        s &&
        typeof s.original === 'string' &&
        typeof s.replacement === 'string' &&
        s.original.trim() !== s.replacement.trim()
    )
    .map((s, idx) => ({
      id: `sug-${idx}-${Date.now()}`,
      original: s.original ?? '',
      replacement: s.replacement ?? '',
      category: (allowedCategories.has(s.category ?? '')
        ? s.category
        : 'grammar') as GrammarCheckResult['suggestions'][number]['category'],
      explanation: s.explanation?.trim() || 'Improves grammar and clarity.',
    }));

  const rawScore = Number(parsed.readabilityScore);
  const readabilityScore = Number.isFinite(rawScore)
    ? Math.max(0, Math.min(100, Math.round(rawScore)))
    : 85;

  return {
    correctedText: parsed.correctedText?.trim() || text,
    summaryNote:
      parsed.summaryNote?.trim() ||
      (suggestions.length === 0
        ? 'Your draft reads cleanly with no grammar or spelling issues detected.'
        : `Found ${suggestions.length} ways to strengthen grammar and clarity.`),
    readabilityScore,
    suggestions,
  };
}
