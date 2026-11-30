import 'dotenv/config';
import {GoogleGenAI, ThinkingLevel, Type} from '@google/genai';
import express, {type NextFunction, type Request, type Response} from 'express';
import JSZip from 'jszip';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

type DeviceType = 'laptop' | 'tablet' | 'mobile';
type TeacherPaymentStatus = 'not_required' | 'pending_review' | 'approved' | 'rejected';
type YapePaymentStatus = 'pending_review' | 'approved' | 'rejected';

interface TeacherPermissions {
  createProjects: boolean;
  editAndFormulate: boolean;
  aiAndGenerators: boolean;
  exportDocuments: boolean;
}

interface RegisteredDevice {
  deviceId: string;
  deviceType: DeviceType;
  label: string;
  firstSeenAt: string;
  lastLoginAt: string;
  userAgentSummary: string;
}

interface StoredPasswordHash {
  salt: string;
  hash: string;
}

type TeacherGender = 'auto' | 'f' | 'm';

interface StoredTeacher {
  id: string;
  fullName: string;
  username: string;
  gender?: TeacherGender;
  password: StoredPasswordHash;
  active: boolean;
  requiresPayment: boolean;
  paymentStatus: TeacherPaymentStatus;
  permissions: TeacherPermissions;
  devices: Partial<Record<DeviceType, RegisteredDevice>>;
  createdAt: string;
  lastLoginAt?: string;
}

interface YapePaymentRecord {
  id: string;
  teacherId?: string;
  username: string;
  fullName: string;
  phone?: string;
  operationCode: string;
  amountSoles: number;
  notes?: string;
  status: YapePaymentStatus;
  verificationMethod?: 'manual_admin' | 'webhook' | 'ai_voucher';
  voucherPreviewDataUrl?: string;
  aiAuditSummary?: string;
  submittedAt: string;
  reviewedAt?: string;
  reviewedBy?: string;
  reviewNote?: string;
}

type SecurityLogKind =
  | 'login_success'
  | 'login_failed'
  | 'blocked_device_limit'
  | 'device_unlinked'
  | 'device_replaced'
  | 'devices_reset'
  | 'account_created'
  | 'account_updated'
  | 'permissions_changed'
  | 'password_reset'
  | 'yape_submitted'
  | 'yape_approved'
  | 'yape_rejected'
  | 'admin_claimed'
  | 'admin_password_changed';

interface SecurityLogEntry {
  id: string;
  timestamp: string;
  kind: SecurityLogKind;
  actor: string;
  targetUser?: string;
  deviceType?: DeviceType;
  deviceId?: string;
  deviceLabel?: string;
  ip?: string;
  detail: string;
  unreadForAdmin?: boolean;
}

interface SecurityStoreData {
  adminCredential: StoredPasswordHash | null;
  teachers: StoredTeacher[];
  payments: YapePaymentRecord[];
  logs: SecurityLogEntry[];
  yapeQrDataUrl?: string | null;
}

interface TokenPayload {
  sid: string;
  role: 'admin' | 'teacher';
  username: string;
  teacherId?: string;
  deviceId?: string;
  deviceType?: DeviceType;
  iat: number;
  exp: number;
}

interface AuthenticatedRequest extends Request {
  authPayload?: TokenPayload;
  teacherRecord?: StoredTeacher;
}

const PORT = Number(process.env.PORT || 3000);
const DATA_DIR = path.resolve(process.cwd(), '.kipuia_data');
const STORE_PATH = path.resolve(DATA_DIR, 'security_store.json');
const SESSION_SECRET_PATH = path.resolve(DATA_DIR, '.session_secret');

function resolveSessionSecret(): string {
  const envSecret = process.env.SESSION_SECRET?.trim();
  if (envSecret && envSecret.length >= 16) {
    return envSecret;
  }
  try {
    if (fs.existsSync(SESSION_SECRET_PATH)) {
      const existing = fs.readFileSync(SESSION_SECRET_PATH, 'utf8').trim();
      if (existing.length >= 32) {
        return existing;
      }
    }
    fs.mkdirSync(DATA_DIR, {recursive: true});
    const generated = crypto.randomBytes(32).toString('hex');
    fs.writeFileSync(SESSION_SECRET_PATH, generated, {encoding: 'utf8', mode: 0o600});
    return generated;
  } catch {
    return crypto.randomBytes(32).toString('hex');
  }
}

const SESSION_SECRET = resolveSessionSecret();
const TOKEN_TTL_MS = 24 * 60 * 60 * 1000;

function resolvePublicOrigin(req: Request): string {
  const fwdProto = (typeof req.headers['x-forwarded-proto'] === 'string'
    ? req.headers['x-forwarded-proto'].split(',')[0].trim()
    : req.protocol || 'https'
  ).toLowerCase();
  const proto = fwdProto === 'http' || fwdProto === 'https' ? fwdProto : 'https';
  const rawHost = (req.get('x-forwarded-host') || req.get('host') || '').split(',')[0].trim();
  const safeHost = rawHost.replace(/[^a-zA-Z0-9.:-]/g, '');
  const isLocalHost = /^(?:localhost|127\.0\.0\.1)(?::\d+)?$/i.test(safeHost);
  if (safeHost && !isLocalHost) {
    return `${proto}://${safeHost}`;
  }
  const envUrl = (process.env.APP_URL || '').trim().replace(/\/+$/, '');
  if (/^https?:\/\/[^/\s]+/i.test(envUrl)) {
    return envUrl;
  }
  if (safeHost) {
    return `${proto}://${safeHost}`;
  }
  return `http://localhost:${PORT}`;
}

const YAPE_RECEIVER_NUMBER = '991975570';
const YAPE_RECEIVER_HOLDER = 'Javier Aguilar Medina';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function stripHtmlTags(raw: string): string {
  return raw
    .replace(/<[^>]+>/g, ' ')
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&#039;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

interface FondepLiveCache {
  fetchedAt: number;
  summaryText: string;
  links: Array<{title: string; uri: string}>;
}

let fondepLiveCache: FondepLiveCache | null = null;
const FONDEP_CACHE_TTL_MS = 60 * 60 * 1000;

async function fetchFondepLiveKnowledge(): Promise<{
  summaryText: string;
  links: Array<{title: string; uri: string}>;
}> {
  const now = Date.now();
  if (fondepLiveCache && now - fondepLiveCache.fetchedAt < FONDEP_CACHE_TTL_MS) {
    return {summaryText: fondepLiveCache.summaryText, links: fondepLiveCache.links};
  }

  const discoveredLinks: Array<{title: string; uri: string}> = [
    {title: 'FONDEP — Portal Oficial (https://www.fondep.gob.pe)', uri: 'https://www.fondep.gob.pe/'},
  ];
  const highlights: string[] = [];

  try {
    const resp = await fetch('https://www.fondep.gob.pe/', {
      signal: AbortSignal.timeout(2800),
      headers: {
        'User-Agent': 'KipuIA-CNPIE/1.0 (+https://www.fondep.gob.pe)',
        Accept: 'text/html,application/xhtml+xml',
      },
    });
    if (resp.ok) {
      const html = await resp.text();
      const titleMatch = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
      const pageTitle = titleMatch ? stripHtmlTags(titleMatch[1]).slice(0, 120) : 'FONDEP Oficial';
      if (pageTitle) {
        highlights.push(`Portal oficial: ${pageTitle}`);
      }

      const headingMatches = [...html.matchAll(/<h[1-4][^>]*>([\s\S]*?)<\/h[1-4]>/gi)];
      for (const m of headingMatches) {
        const clean = stripHtmlTags(m[1]);
        if (clean.length >= 18 && clean.length <= 160 && !highlights.includes(clean)) {
          highlights.push(clean);
        }
        if (highlights.length >= 7) break;
      }

      const linkMatches = [...html.matchAll(/<a[^>]+href=["'](https?:\/\/[^"']*fondep\.gob\.pe[^"']*)["'][^>]*>([\s\S]*?)<\/a>/gi)];
      const seen = new Set<string>(['https://www.fondep.gob.pe/']);
      for (const lm of linkMatches) {
        const uri = lm[1].trim();
        const label = stripHtmlTags(lm[2]).slice(0, 95);
        if (
          uri &&
          !seen.has(uri) &&
          label.length >= 8 &&
          /(cnpie|red|innovaci|ganador|concurso|proyecto|bases|observatorio|publicaci)/i.test(`${uri} ${label}`)
        ) {
          seen.add(uri);
          discoveredLinks.push({title: `${label} — FONDEP`, uri});
          if (discoveredLinks.length >= 4) break;
        }
      }
    }
  } catch {
    // Fallback graceful: usar conocimiento curado oficial de fondep.gob.pe
  }

  const summaryText =
    highlights.length > 0
      ? `PORTAL OFICIAL HTTPS://WWW.FONDEP.GOB.PE (en vivo): ${highlights.join(' | ')}. Secciones clave: CNPIE (Concurso Nacional de Proyectos de Innovación Educativa), RED (Red de Docentes Innovadores y banco de experiencias), Observatorio Nacional de Innovación Educativa y Laboratorio de Innovación Educativa.`
      : `PORTAL OFICIAL HTTPS://WWW.FONDEP.GOB.PE: Fondo Nacional de Desarrollo de la Educación Peruana — CNPIE (Concurso Nacional de Proyectos de Innovación Educativa), RED de Docentes Innovadores (repositorio de proyectos ganadores anteriores), Observatorio de Innovación Educativa y asistencia técnica a IIEE públicas.`;

  fondepLiveCache = {
    fetchedAt: now,
    summaryText,
    links: discoveredLinks,
  };
  return {summaryText, links: discoveredLinks};
}

// Precarga en segundo plano el portal fondep.gob.pe para que las consultas de KIPU tengan 0 ms de espera
setTimeout(() => {
  void fetchFondepLiveKnowledge().catch(() => undefined);
}, 500);

type KipuModuleMode = 'dialogue' | 'research' | 'logic' | 'analysis' | 'creator';
type KipuReasoningLevel = 'rapido' | 'analitico' | 'profundo';

function normalizeKipuModuleMode(raw: unknown): KipuModuleMode {
  if (
    raw === 'research' ||
    raw === 'logic' ||
    raw === 'analysis' ||
    raw === 'creator' ||
    raw === 'dialogue'
  ) {
    return raw;
  }
  return 'dialogue';
}

function normalizeKipuReasoningLevel(raw: unknown, moduleMode: KipuModuleMode): KipuReasoningLevel {
  if (raw === 'rapido' || raw === 'analitico' || raw === 'profundo') {
    return raw;
  }
  if (moduleMode === 'logic') return 'profundo';
  if (moduleMode === 'research' || moduleMode === 'analysis' || moduleMode === 'creator') {
    return 'analitico';
  }
  return 'rapido';
}

function toGeminiThinkingLevel(level: KipuReasoningLevel): ThinkingLevel {
  if (level === 'profundo') return ThinkingLevel.HIGH;
  if (level === 'analitico') return ThinkingLevel.MEDIUM;
  return ThinkingLevel.LOW;
}

function extractUrlsFromText(text: string): string[] {
  const matches = text.match(/https?:\/\/[^\s"'<>)]+/gi) || [];
  return [...new Set(matches)].slice(0, 6);
}

function shouldRunLiveWebSearch(query: string, moduleMode: KipuModuleMode = 'dialogue'): boolean {
  if (moduleMode === 'research') return true;
  const q = query.trim();
  if (!q) return false;
  if (/https?:\/\//i.test(q)) return true;
  return /fondep\.gob|internet|busca|en vivo|actualiz|enlace|link|fuente|ganador(?:es)?\s+anterior|repositorio|observatorio|norma|resoluci[oó]n|minedu|estad[ií]stica|inei|enla|unesco|noticia|web|portal|ejemplo(?:s)?\s+ganador|red\s+de\s+docentes|investiga|contrasta|verifica|datos\s+actual/i.test(
    q
  );
}

async function extractWordDocxText(base64Data: string): Promise<string> {
  try {
    const buffer = Buffer.from(base64Data, 'base64');
    const zip = await JSZip.loadAsync(buffer);
    const parts: string[] = [];
    const candidateFiles = Object.keys(zip.files).filter(
      (name) =>
        /^word\/(?:document|header\d*|footer\d*|footnotes)\.xml$/i.test(name) &&
        !zip.files[name].dir
    );
    candidateFiles.sort();
    for (const fileName of candidateFiles) {
      const xml = await zip.files[fileName].async('text');
      const withBreaks = xml
        .replace(/<\/w:p>/gi, '\n')
        .replace(/<\/w:tr>/gi, '\n')
        .replace(/<\/w:tc>/gi, ' | ')
        .replace(/<w:tab\/>/gi, '\t');
      const plain = stripHtmlTags(withBreaks);
      if (plain) parts.push(plain);
    }
    return parts.join('\n').replace(/\n{3,}/g, '\n\n').trim().slice(0, 18_000);
  } catch {
    return '';
  }
}

interface IncomingAttachment {
  name?: unknown;
  mimeType?: unknown;
  kind?: unknown;
  base64?: unknown;
  textExcerpt?: unknown;
}

async function buildAttachmentPartsForGemini(
  rawAttachments: unknown
): Promise<{
  parts: Array<{text?: string; inlineData?: {mimeType: string; data: string}}>;
  summaryLabels: string[];
}> {
  if (!Array.isArray(rawAttachments) || rawAttachments.length === 0) {
    return {parts: [], summaryLabels: []};
  }
  const parts: Array<{text?: string; inlineData?: {mimeType: string; data: string}}> = [];
  const summaryLabels: string[] = [];

  for (const item of rawAttachments.slice(0, 4)) {
    if (!item || typeof item !== 'object') continue;
    const att = item as IncomingAttachment;
    const name = sanitizeString(att.name, 120) || 'archivo';
    const mimeType = sanitizeString(att.mimeType, 100).toLowerCase();
    const kind = sanitizeString(att.kind, 20);
    const base64 = typeof att.base64 === 'string' ? att.base64.replace(/\s+/g, '') : '';
    const textExcerpt = sanitizeString(att.textExcerpt, 18_000);

    // PDF o Imágenes: lectura multimodal nativa con inlineData
    if (
      base64 &&
      base64.length <= 6_500_000 &&
      (mimeType === 'application/pdf' ||
        mimeType === 'image/png' ||
        mimeType === 'image/jpeg' ||
        mimeType === 'image/webp' ||
        kind === 'pdf' ||
        kind === 'image')
    ) {
      const safeMime =
        mimeType === 'application/pdf' || mimeType.startsWith('image/')
          ? mimeType
          : kind === 'pdf'
          ? 'application/pdf'
          : 'image/png';
      parts.push({text: `[Archivo adjunto para análisis: ${name} (${safeMime})]`});
      parts.push({inlineData: {mimeType: safeMime, data: base64}});
      summaryLabels.push(`${name} (${safeMime})`);
      continue;
    }

    // Word .docx -> extraer XML con JSZip
    if (
      base64 &&
      base64.length <= 6_500_000 &&
      (name.toLowerCase().endsWith('.docx') ||
        mimeType.includes('wordprocessingml'))
    ) {
      const extracted = await extractWordDocxText(base64);
      const bodyText = extracted || textExcerpt;
      if (bodyText) {
        parts.push({
          text: `[Contenido extraído de documento Word "${name}"]:\n${bodyText.slice(0, 16_000)}`,
        });
        summaryLabels.push(`${name} (Word .docx)`);
      }
      continue;
    }

    // Legacy .doc / HTML-Word / Texto / CSV / JSON / Código
    if (textExcerpt) {
      parts.push({
        text: `[Contenido del archivo "${name}"]:\n${textExcerpt.slice(0, 16_000)}`,
      });
      summaryLabels.push(`${name}`);
    } else if (base64 && base64.length <= 4_000_000) {
      try {
        const decoded = Buffer.from(base64, 'base64').toString('utf8');
        const cleaned = stripHtmlTags(decoded.replace(/<style[\s\S]*?<\/style>/gi, ' '))
          .replace(/[^\x20-\x7E\xA0-\xFF\n\r\t]/g, ' ')
          .replace(/\s+/g, ' ')
          .trim()
          .slice(0, 14_000);
        if (cleaned.length >= 20) {
          parts.push({
            text: `[Texto extraído del archivo "${name}"]:\n${cleaned}`,
          });
          summaryLabels.push(`${name}`);
        }
      } catch {
        // Ignorar archivo binario ilegible
      }
    }
  }

  return {parts, summaryLabels};
}

function sanitizeSvgMarkup(rawSvg: string): string {
  const match = rawSvg.match(/<svg[\s\S]*?<\/svg>/i);
  if (!match) return '';
  return match[0]
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, '')
    .replace(/<(?:iframe|object|embed|meta|link)[\s\S]*?(?:<\/(?:iframe|object|embed)>|\/>|>)/gi, '')
    .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/(?:href|xlink:href)\s*=\s*(?:"(?:javascript:|data:text\/html|https?:)[^"]*"|'(?:javascript:|data:text\/html|https?:)[^']*')/gi, '')
    .replace(/javascript:/gi, '')
    .trim();
}

async function fetchFastWebSnippets(query: string): Promise<{
  snippetsText: string;
  sources: Array<{title: string; uri: string}>;
}> {
  const cleanQuery = query.trim().slice(0, 180);
  if (!cleanQuery) return {snippetsText: '', sources: []};

  const sources: Array<{title: string; uri: string}> = [];
  const snippets: string[] = [];
  const seenUris = new Set<string>();

  const addSource = (title: string, uri: string) => {
    if (!uri.startsWith('http') || seenUris.has(uri)) return;
    seenUris.add(uri);
    sources.push({title: title.slice(0, 120) || uri, uri});
  };

  const fondepTask = (async () => {
    try {
      const fondep = await fetchFondepLiveKnowledge();
      if (fondep.summaryText) {
        snippets.push(`- [fondep.gob.pe]: ${fondep.summaryText}`);
      }
      for (const l of fondep.links.slice(0, 2)) {
        addSource(l.title, l.uri);
      }
    } catch {
      // ignore fondep cache errors
    }
  })();

  const ddgTask = (async () => {
    try {
      const isFondepTopic = /fondep|cnpie|ganador|innovaci|anexo|rubro|red\s+docente|escuela|proyecto/i.test(
        cleanQuery
      );
      const q = isFondepTopic ? `${cleanQuery} site:fondep.gob.pe` : cleanQuery;
      const resp = await fetch(
        `https://api.duckduckgo.com/?q=${encodeURIComponent(q)}&format=json&no_html=1&skip_disambig=1`,
        {signal: AbortSignal.timeout(1700), headers: {'User-Agent': 'KipuIA-CNPIE/1.0'}}
      );
      if (!resp.ok) return;
      const data = (await resp.json()) as {
        Heading?: string;
        AbstractText?: string;
        AbstractURL?: string;
        RelatedTopics?: Array<{Text?: string; FirstURL?: string}>;
      };
      if (data.AbstractText && data.AbstractText.trim()) {
        snippets.push(`- [Web · ${data.Heading || 'Resumen'}]: ${data.AbstractText.trim().slice(0, 380)}`);
        if (data.AbstractURL) addSource(data.Heading || 'Referencia web', data.AbstractURL);
      }
      if (Array.isArray(data.RelatedTopics)) {
        for (const topic of data.RelatedTopics.slice(0, 2)) {
          if (topic?.Text && topic?.FirstURL) {
            snippets.push(`- [Web relacionado]: ${topic.Text.trim().slice(0, 240)}`);
            addSource(topic.Text.split(' - ')[0] || 'Recurso web', topic.FirstURL);
          }
        }
      }
    } catch {
      // ignore timeout/network errors on fast supplemental search
    }
  })();

  const wikiTask = (async () => {
    try {
      const resp = await fetch(
        `https://es.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
          cleanQuery
        )}&utf8=&format=json&srlimit=3`,
        {signal: AbortSignal.timeout(1700), headers: {'User-Agent': 'KipuIA-CNPIE/1.0'}}
      );
      if (!resp.ok) return;
      const data = (await resp.json()) as {
        query?: {
          search?: Array<{title?: string; pageid?: number; snippet?: string}>;
        };
      };
      const items = data.query?.search || [];
      for (const item of items.slice(0, 3)) {
        const title = (item.title || '').trim();
        const snippet = stripHtmlTags(item.snippet || '');
        if (title && snippet) {
          snippets.push(`- [Wikipedia ES · ${title}]: ${snippet.slice(0, 280)}`);
          addSource(
            `${title} — Wikipedia`,
            `https://es.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, '_'))}`
          );
        }
      }
    } catch {
      // ignore timeout/network errors on fast supplemental search
    }
  })();

  await Promise.race([
    Promise.allSettled([fondepTask, ddgTask, wikiTask]),
    new Promise<void>((resolve) => setTimeout(resolve, 850)),
  ]);

  return {
    snippetsText: snippets.join('\n'),
    sources: sources.slice(0, 5),
  };
}

const robotRateLimits = new Map<string, {count: number; resetAt: number}>();
const ROBOT_RATE_WINDOW_MS = 60_000;
const ROBOT_RATE_MAX = 35;

function isRobotRateLimited(ip: string): boolean {
  const now = Date.now();
  const entry = robotRateLimits.get(ip);
  if (!entry || now > entry.resetAt) {
    robotRateLimits.set(ip, {count: 1, resetAt: now + ROBOT_RATE_WINDOW_MS});
    return false;
  }
  entry.count += 1;
  return entry.count > ROBOT_RATE_MAX;
}

function stripMarkdownForSpeech(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '$1')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1')
    .replace(/^\s*[-*•]\s+/gm, '')
    .replace(/\n{2,}/g, '. ')
    .replace(/\n/g, ' ')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

const OFFICIAL_CNPIE_BASES_KNOWLEDGE = `
BASES OFICIALES DEL CONCURSO NACIONAL DE PROYECTOS DE INNOVACIÓN EDUCATIVA - CNPIE 2027 (RGE N° 0006-2026-FONDEP · https://www.fondep.gob.pe):
1. CATEGORÍAS Y ANEXOS:
- Categoría 1 · Consolidados (Anexo N° 2A, Línea 1): 2 años o más de implementación verificable en aula/IE. Secciones 1 a 6 (incluye Resultados 6.1.1 Antes vs. Después y 6.1.2 monitoreo en 2 momentos refrendado por Dirección). Financiamiento: hasta S/ 18,000 (IIEE EIB amazónicas hasta S/ 21,600), proporción obligatoria 70% Bienes / 30% Servicios.
- Categoría 2 · Promisorios (Anexo N° 2B, Línea 1): en formulación o menos de 2 años de ejecución. Secciones 1 a 5 (Intencionalidad, Originalidad, Pertinencia, Participación/Tablas, Sostenibilidad). Financiamiento: hasta S/ 18,000 (EIB amazónico S/ 21,600), proporción 70% Bienes / 30% Servicios.
- Categoría 3 · Productivos MSE-SFT (Anexo N° 2C, Línea 1): exclusivo para Secundaria con Formación Técnica vinculada a especialidad y módulo CNOF. Exige Design Thinking con Prototipo V1 y V2 validado, Customer Journey, Mapas de Empatía y articulación con sector productivo/CETPRO/IEST. Financiamiento: hasta S/ 70,000, proporción obligatoria 80% Bienes / 20% Servicios.
- Categoría 4 · IAPE - Investigación-Acción Participativa Educativa (Anexo N° 2D, Línea 2): docentes y estudiantes como co-investigadores. Exige diagnóstico con contraste de 4+ fuentes, Ruta Metodológica Espiral en 4 momentos (deconstrucción, planificación, acción/observación y reflexión con devolución de hallazgos), triangulación y resguardo ético (consentimiento/asentimiento Ley N° 29733). Financiamiento: hasta S/ 14,000, proporción 70% Bienes / 30% Servicios.
2. BONIFICACIONES OFICIALES (Numeral 15.4.2.3):
- +10%: Rural 1, Zona VRAEM o Zona de Frontera.
- +5%: Rural 2, EIB, Multigrado, Unidocente o MSE-SFT.
- +2 puntos adicionales: Convenio vigente con CETPRO, IEST o entidad del sector productivo.
3. CRITERIOS DE CALIDAD NIVEL IV Y REGLAS DEL APLICATIVO KIPUIA:
- Regla obligatoria de inicio: Ningún proyecto debe redactarse sin describir antes con precisión la problemática educativa real de la escuela (qué competencia/aprendizaje está afectado, en qué ciclo/grados, con qué cifra diagnóstica inicial y qué causas pedagógicas se detectaron).
- Regla de extensión (-100 palabras): KipuIA calibra cada rubro a 100 palabras menos que el tope equivalente de la plataforma RED FONDEP para asegurar precisión sin desbordes.
- Intencionalidad: Diagnóstico con evidencias reales (SIAGIE, ENLA, Evaluación Diagnóstica), mínimo 3 causas directas y 3 efectos en Árbol de Problemas, Objetivos SMART (verbo infinitivo + cambio + población + meta % + plazo 2027) coherentes con el Árbol de Objetivos.
- Originalidad y Pertinencia: Valor agregado frente a enseñanza tradicional, 4+ necesidades estudiantiles sustentadas y 4+ demandas territoriales/lingüísticas/socioculturales.
- Participación y Gestión (Cuadro A y Cuadro B Anexo N° 5): 3+ actores internos y 3+ externos; coherencia estricta entre actividades del Cuadro A 2027 y presupuesto del Cuadro B Anexo N° 5 respetando topes 70/30 u 80/20.
- Evidencias obligatorias: Video público en YouTube (máximo 3 minutos), actas/evidencias PDF diagnósticas y territoriales, instrumentos propios por categoría y Anexos 3 y 4 firmados.
`.trim();

const FONDEP_WINNING_PROJECTS_ARCHIVE = `
REPOSITORIO EXPERTO DE PROYECTOS ANTERIORES PRESENTADOS Y GANADORES DEL FONDEP (CNPIE 2019–2026 · RED https://www.fondep.gob.pe) Y CRITERIOS DE JURADO:
1. PATRONES DE PROYECTOS GANADORES POR LÍNEA TEMÁTICA:
- Lectura, Oralidad y EIB (Rural/Urbano/Amazónico): Proyectos ganadores en Huancavelica, Cusco, Puno, Ucayali, Amazonas y Lima combinan "Tertulias dialógicas intergeneracionales", "Radios o podcast escolares en lengua originaria y castellano", "Bibliotecas vivas itinerantes con sabios/yachaq de la comunidad" y producción de libros cartoneros o relatos locales vinculados al CNEB.
- Matemática y Pensamiento Lógico: Ganadores destacan por "Etnomatemática y modelación real" (uso de yupana, taptana, tejidos, planos de parcelas, costos de feria escolar y regletas manipulables antes de simbolizar) logrando saltos medibles del nivel Inicio/En Proceso al Nivel Logrado en ENLA/ERA.
- Ciencia, Indagación y Sostenibilidad Ambiental: Ganadores implementan "Laboratorios vivos de agua, suelo y biodiversidad" (sensores de bajo costo, biohuertos con riego tecnificado, monitoreo de calidad del agua del río local, compostaje escolar científico) con cuadernos de campo y ferias comunales.
- Productivos MSE-SFT (Anexo 2C): Proyectos ganadores articulan módulos CNOF reales (agroindustria de granos andinos/frutales amazónicos, textilería con teñido natural, carpintería ecoeficiente, panificación nutritiva) validados en 2 iteraciones (Prototipo V1 -> testeo con clientes y CETPRO/empresa local -> Prototipo V2 mejorado) y plan comercial estudiantil.
- IAPE (Anexo 2D): Ganadores demuestran co-investigación auténtica donde estudiantes aplican entrevistas, observación participante, análisis colaborativo en 4 ciclos espirales y asambleas de devolución ética (con asentimiento informado Ley 29733).
- Bienestar, Convivencia e Inclusión (EBE/EBA): Círculos restaurativos, diseño universal (DUA) con kits multisensoriales de bajo costo, tutoría entre pares y microemprendimientos juveniles en EBA.
2. CRÍTICA EXPERTA QUE MARCA LA DIFERENCIA (POR QUÉ UNOS GANAN Y OTROS SON OBSERVADOS):
- Error frecuente #1: Redactar problemas genéricos sin cifra de línea base ("los estudiantes no leen bien"). Un ganador escribe: "El 64% de estudiantes de 4° y 5° de primaria de la IE N° ... se ubica en nivel Inicio en competencia Lee diversos tipos de textos según la Evaluación Diagnóstica 2026...".
- Error frecuente #2: Culpar únicamente a factores externos (pobreza, padres, falta de señal) en vez de causas pedagógicas transformables desde la práctica docente.
- Error frecuente #3: Pedir compras de tecnología/equipos sin explicar la estrategia didáctica disruptiva que justifica cada bien en el Cuadro B.
- Error frecuente #4: Proponer actividades copiadas de otro proyecto sin anclaje territorial ni evidencias verificables en el Video de 3 minutos.
`.trim();

function getPaymentWebhookSecret(): string {
  return (process.env.PAYMENT_WEBHOOK_SECRET || '').trim();
}

function getAdminAlertWebhookUrl(): string {
  return (process.env.ADMIN_ALERT_WEBHOOK_URL || '').trim();
}

function getWhatsAppCloudConfig(): {token: string; phoneNumberId: string} | null {
  const token = (process.env.WHATSAPP_CLOUD_TOKEN || '').trim();
  const phoneNumberId = (process.env.WHATSAPP_PHONE_NUMBER_ID || '').trim();
  if (!token || !phoneNumberId) return null;
  return {token, phoneNumberId};
}

function getYapePublicConfig() {
  return {
    number: YAPE_RECEIVER_NUMBER,
    holder: YAPE_RECEIVER_HOLDER,
    autoVerifySupported: Boolean(getPaymentWebhookSecret() || getGeminiClient()),
    webhookVerifySupported: Boolean(getPaymentWebhookSecret()),
    aiVoucherVerifySupported: Boolean(getGeminiClient()),
    autoAlertSupported: Boolean(getWhatsAppCloudConfig() || getAdminAlertWebhookUrl()),
    qrImageDataUrl: store.yapeQrDataUrl || null,
  };
}

interface VoucherAnalysisResult {
  isYapeReceipt: boolean;
  operationCode: string;
  amountSoles: number;
  receiverName: string;
  receiverPhoneHint: string;
  senderName: string;
  dateTimeText: string;
  matchesOfficialReceiver: boolean;
  confidence: 'high' | 'medium' | 'low';
  summary: string;
}

function parseSafeImageDataUrl(
  raw: unknown,
  maxBase64Len = 2_600_000
): {mimeType: string; base64: string; dataUrl: string} | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  const match = trimmed.match(/^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/);
  if (!match) return null;
  const mimeType = match[1];
  const base64 = match[2];
  if (!base64 || base64.length < 100 || base64.length > maxBase64Len) return null;
  return {mimeType, base64, dataUrl: `data:${mimeType};base64,${base64}`};
}

function normalizeAccentsUpper(raw: string): string {
  return raw
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toUpperCase()
    .trim();
}

function normalizeOpCodeForMatch(raw: string): string {
  return raw.replace(/[^A-Z0-9]/gi, '').toUpperCase().replace(/^0+/, '');
}

function doesReceiverMatchOfficial(receiverName: string, receiverPhoneHint: string): boolean {
  const normName = normalizeAccentsUpper(receiverName);
  const digits = receiverPhoneHint.replace(/\D/g, '');
  const phoneMatches =
    digits === YAPE_RECEIVER_NUMBER ||
    digits.endsWith('991975570') ||
    (digits.length >= 3 && digits.endsWith('570') && (normName.includes('JAVIER') || normName.includes('AGUILAR')));
  const nameMatches =
    (normName.includes('JAVIER') && (normName.includes('AGUILAR') || normName.includes('MEDINA'))) ||
    (normName.includes('AGUILAR') && normName.includes('MEDINA'));
  return Boolean(phoneMatches || nameMatches);
}

async function analyzeYapeVoucherWithGemini(
  mimeType: string,
  base64: string
): Promise<VoucherAnalysisResult | null> {
  const ai = getGeminiClient();
  if (!ai) return null;

  const prompt = `Analiza esta imagen y determina si corresponde a un comprobante oficial de pago Yape (o transferencia hacia Yape en Perú).
Extrae exactamente en JSON los campos encontrados:
- isYapeReceipt: true solo si es claramente una constancia/captura de pago Yape realizada con éxito ("¡Yapeaste!", "Transferencia exitosa", monto en S/, nro de operación). False si es otra imagen o captura inválida.
- operationCode: código o número de operación visible (solo dígitos/letras sin espacios, vacío si no es legible).
- amountSoles: número decimal del monto transferido en soles (0 si no se distingue).
- receiverName: nombre completo o parcial del destinatario mostrado en la constancia.
- receiverPhoneHint: número o últimos dígitos visibles del destinatario (ej. 991975570 o *** *** 570).
- senderName: nombre del remitente si aparece.
- dateTimeText: fecha y hora mostrada en el comprobante.
- confidence: "high", "medium" o "low" según la claridad y autenticidad visual del comprobante.
- summary: resumen breve en español (máx 140 caracteres) de lo observado en la captura.`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9500);
  try {
    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: [
        {
          role: 'user',
          parts: [
            {inlineData: {mimeType, data: base64}},
            {text: prompt},
          ],
        },
      ],
      config: {
        abortSignal: controller.signal,
        responseMimeType: 'application/json',
        thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
      },
    });
    const rawText = (response.text || '').trim();
    if (!rawText) return null;
    const parsed = JSON.parse(rawText) as Partial<VoucherAnalysisResult>;
    const receiverName = sanitizeString(parsed.receiverName, 120);
    const receiverPhoneHint = sanitizeString(parsed.receiverPhoneHint, 40);
    const operationCode = sanitizeString(parsed.operationCode, 32).replace(/\s+/g, '').toUpperCase();
    const amountNum = Number(parsed.amountSoles);
    const amountSoles = Number.isFinite(amountNum) && amountNum > 0 ? Math.round(amountNum * 100) / 100 : 0;
    const isYapeReceipt = Boolean(parsed.isYapeReceipt);
    const confidence =
      parsed.confidence === 'high' || parsed.confidence === 'medium' ? parsed.confidence : 'low';
    const matchesOfficialReceiver =
      isYapeReceipt && doesReceiverMatchOfficial(receiverName, receiverPhoneHint);
    return {
      isYapeReceipt,
      operationCode,
      amountSoles,
      receiverName,
      receiverPhoneHint,
      senderName: sanitizeString(parsed.senderName, 100),
      dateTimeText: sanitizeString(parsed.dateTimeText, 80),
      matchesOfficialReceiver,
      confidence,
      summary:
        sanitizeString(parsed.summary, 180) ||
        (isYapeReceipt
          ? `Comprobante Yape Op. ${operationCode || 'N/D'} por S/ ${amountSoles.toFixed(2)}.`
          : 'La imagen adjunta no corresponde a un comprobante válido de Yape.'),
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function buildYapeAlertUrls(record: YapePaymentRecord) {
  const text = [
    `ALERTA PAGO YAPE - KIPUIA CNPIE 2027`,
    `Docente: ${record.fullName} (@${record.username})`,
    `Monto: S/ ${record.amountSoles.toFixed(2)}`,
    `Cod. Operacion: ${record.operationCode}`,
    record.phone ? `Celular origen: ${record.phone}` : '',
    record.notes ? `Nota: ${record.notes}` : '',
    `Receptor Yape: ${YAPE_RECEIVER_NUMBER} (${YAPE_RECEIVER_HOLDER})`,
  ]
    .filter(Boolean)
    .join('\n');
  const encoded = encodeURIComponent(text);
  return {
    messageText: text,
    whatsappAlertUrl: `https://wa.me/51${YAPE_RECEIVER_NUMBER}?text=${encoded}`,
    smsAlertUrl: `sms:+51${YAPE_RECEIVER_NUMBER}?body=${encoded}`,
  };
}

async function dispatchAdminYapeAlert(record: YapePaymentRecord): Promise<{
  dispatched: boolean;
  channel: 'whatsapp_cloud' | 'webhook' | 'manual_whatsapp_link';
  detail: string;
}> {
  const {messageText} = buildYapeAlertUrls(record);
  const waCloud = getWhatsAppCloudConfig();
  if (waCloud) {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 4500);
      const resp = await fetch(
        `https://graph.facebook.com/v20.0/${encodeURIComponent(waCloud.phoneNumberId)}/messages`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${waCloud.token}`,
          },
          body: JSON.stringify({
            messaging_product: 'whatsapp',
            to: `51${YAPE_RECEIVER_NUMBER}`,
            type: 'text',
            text: {body: messageText},
          }),
          signal: controller.signal,
        }
      );
      clearTimeout(timeout);
      if (resp.ok) {
        return {
          dispatched: true,
          channel: 'whatsapp_cloud',
          detail: `Alerta automática enviada por WhatsApp Cloud API al +51 ${YAPE_RECEIVER_NUMBER}.`,
        };
      }
    } catch {
      // fallback below
    }
  }

  const webhookUrl = getAdminAlertWebhookUrl();
  if (webhookUrl) {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 4500);
      const resp = await fetch(webhookUrl, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          event: 'yape_payment_submitted',
          targetPhone: `+51${YAPE_RECEIVER_NUMBER}`,
          receiverHolder: YAPE_RECEIVER_HOLDER,
          payment: record,
          message: messageText,
        }),
        signal: controller.signal,
      });
      clearTimeout(timeout);
      if (resp.ok) {
        return {
          dispatched: true,
          channel: 'webhook',
          detail: `Alerta automática enviada al puente de mensajería para el ${YAPE_RECEIVER_NUMBER}.`,
        };
      }
    } catch {
      // fallback to manual link
    }
  }

  return {
    dispatched: false,
    channel: 'manual_whatsapp_link',
    detail: `Alerta registrada en el panel del Administrador. Usa el botón de WhatsApp/SMS para avisar directo al ${YAPE_RECEIVER_NUMBER}.`,
  };
}

const DEFAULT_PERMISSIONS: TeacherPermissions = {
  createProjects: true,
  editAndFormulate: true,
  aiAndGenerators: true,
  exportDocuments: true,
};

function sanitizeString(input: unknown, maxLen: number): string {
  if (typeof input !== 'string') return '';
  return input.trim().slice(0, maxLen);
}

function isValidDeviceType(val: unknown): val is DeviceType {
  return val === 'laptop' || val === 'tablet' || val === 'mobile';
}

function getDeviceTypeLabel(dt: DeviceType): string {
  if (dt === 'laptop') return 'Laptop';
  if (dt === 'tablet') return 'Tablet';
  return 'Celular';
}

function normalizePermissions(raw: unknown): TeacherPermissions {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  return {
    createProjects: typeof obj.createProjects === 'boolean' ? obj.createProjects : true,
    editAndFormulate: typeof obj.editAndFormulate === 'boolean' ? obj.editAndFormulate : true,
    aiAndGenerators: typeof obj.aiAndGenerators === 'boolean' ? obj.aiAndGenerators : true,
    exportDocuments: typeof obj.exportDocuments === 'boolean' ? obj.exportDocuments : true,
  };
}

function hashPasswordScrypt(plainPassword: string): StoredPasswordHash {
  const salt = crypto.randomBytes(16).toString('hex');
  const hash = crypto.scryptSync(plainPassword, salt, 64).toString('hex');
  return {salt, hash};
}

function verifyPasswordScrypt(plainPassword: string, stored: StoredPasswordHash): boolean {
  try {
    const derived = crypto.scryptSync(plainPassword, stored.salt, 64);
    const expected = Buffer.from(stored.hash, 'hex');
    if (derived.length !== expected.length) return false;
    return crypto.timingSafeEqual(derived, expected);
  } catch {
    return false;
  }
}

function verifyConstantTimeString(input: string, expected: string): boolean {
  const a = crypto.createHash('sha256').update(input).digest();
  const b = crypto.createHash('sha256').update(expected).digest();
  return crypto.timingSafeEqual(a, b);
}

function signSessionToken(payload: Omit<TokenPayload, 'iat' | 'exp' | 'sid'>): string {
  const now = Date.now();
  const fullPayload: TokenPayload = {
    ...payload,
    sid: crypto.randomUUID(),
    iat: now,
    exp: now + TOKEN_TTL_MS,
  };
  const body = Buffer.from(JSON.stringify(fullPayload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
  return `${body}.${sig}`;
}

function verifySessionToken(token: string): TokenPayload | null {
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [body, sig] = parts;
  if (!body || !sig) return null;
  try {
    const expectedSig = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
    const sigBuf = Buffer.from(sig, 'utf8');
    const expBuf = Buffer.from(expectedSig, 'utf8');
    if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
      return null;
    }
    const parsed = JSON.parse(Buffer.from(body, 'base64url').toString('utf8')) as TokenPayload;
    if (!parsed || typeof parsed.exp !== 'number' || Date.now() > parsed.exp) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function loadStore(): SecurityStoreData {
  try {
    if (fs.existsSync(STORE_PATH)) {
      const raw = fs.readFileSync(STORE_PATH, 'utf8');
      const parsed = JSON.parse(raw) as Partial<SecurityStoreData>;
      return {
        adminCredential: parsed.adminCredential || null,
        teachers: Array.isArray(parsed.teachers) ? parsed.teachers : [],
        payments: Array.isArray(parsed.payments) ? parsed.payments : [],
        logs: Array.isArray(parsed.logs) ? parsed.logs : [],
        yapeQrDataUrl: typeof parsed.yapeQrDataUrl === 'string' ? parsed.yapeQrDataUrl : null,
      };
    }
  } catch {
    // Fallback to clean store
  }
  return {
    adminCredential: null,
    teachers: [],
    payments: [],
    logs: [],
    yapeQrDataUrl: null,
  };
}

function saveStore(store: SecurityStoreData): void {
  fs.mkdirSync(DATA_DIR, {recursive: true});
  const tmpPath = path.resolve(DATA_DIR, `security_store.${process.pid}.tmp`);
  fs.writeFileSync(tmpPath, JSON.stringify(store, null, 2), {encoding: 'utf8', mode: 0o600});
  fs.renameSync(tmpPath, STORE_PATH);
}

let store: SecurityStoreData = loadStore();

function appendSecurityLog(
  entry: Omit<SecurityLogEntry, 'id' | 'timestamp'>
): SecurityLogEntry {
  const full: SecurityLogEntry = {
    ...entry,
    id: `log_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`,
    timestamp: new Date().toISOString(),
  };
  store.logs = [full, ...store.logs].slice(0, 500);
  return full;
}

function normalizeTeacherGender(raw: unknown): TeacherGender {
  return raw === 'f' || raw === 'm' ? raw : 'auto';
}

function toTeacherSummary(t: StoredTeacher) {
  return {
    id: t.id,
    fullName: t.fullName,
    username: t.username,
    gender: normalizeTeacherGender(t.gender),
    active: t.active,
    requiresPayment: t.requiresPayment,
    paymentStatus: t.paymentStatus,
    permissions: t.permissions,
    devices: t.devices,
    createdAt: t.createdAt,
    lastLoginAt: t.lastLoginAt,
  };
}

const ADMIN_USERNAME = (process.env.ADMIN_USERNAME || 'Javier').trim() || 'Javier';

function getEnvAdminPasscode(): string {
  return (process.env.ADMIN_PASSCODE || '').trim();
}

function isReservedAdminUsername(raw: string): boolean {
  const upper = raw.trim().toUpperCase();
  return (
    upper === ADMIN_USERNAME.toUpperCase() ||
    upper === 'JAVIER' ||
    upper === 'ADMIN' ||
    upper === 'ADMINISTRADOR'
  );
}

function getClientIp(req: Request): string {
  const fwd = req.headers['x-forwarded-for'];
  if (typeof fwd === 'string' && fwd.trim()) {
    return fwd.split(',')[0].trim().slice(0, 48);
  }
  return (req.ip || 'unknown').slice(0, 48);
}

// Control básico de intentos fallidos por IP + usuario (anti fuerza bruta)
const failedLoginBuckets = new Map<string, {count: number; resetAt: number}>();
const RATE_WINDOW_MS = 5 * 60 * 1000;
const MAX_FAILED_ATTEMPTS = 8;

function isLoginRateLimited(key: string): boolean {
  const rec = failedLoginBuckets.get(key);
  if (!rec) return false;
  if (Date.now() > rec.resetAt) {
    failedLoginBuckets.delete(key);
    return false;
  }
  return rec.count >= MAX_FAILED_ATTEMPTS;
}

function recordFailedLoginAttempt(key: string): void {
  const now = Date.now();
  const rec = failedLoginBuckets.get(key);
  if (!rec || now > rec.resetAt) {
    failedLoginBuckets.set(key, {count: 1, resetAt: now + RATE_WINDOW_MS});
  } else {
    rec.count += 1;
  }
}

function clearFailedLoginAttempts(key: string): void {
  failedLoginBuckets.delete(key);
}

function requireAuth(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  const header = req.headers.authorization || '';
  if (!header.startsWith('Bearer ')) {
    res.status(401).json({error: 'Sesión no autenticada.'});
    return;
  }
  const token = header.slice('Bearer '.length).trim();
  const payload = verifySessionToken(token);
  if (!payload) {
    res.status(401).json({error: 'Tu sesión expiró o no es válida. Vuelve a iniciar sesión.'});
    return;
  }

  if (payload.role === 'teacher') {
    const teacher = store.teachers.find((t) => t.id === payload.teacherId);
    if (!teacher) {
      res.status(401).json({code: 'SESSION_REVOKED', error: 'Cuenta de docente no encontrada.'});
      return;
    }
    if (!teacher.active) {
      res.status(403).json({
        code: 'ACCOUNT_SUSPENDED',
        error: 'Tu cuenta docente ha sido desactivada por el Administrador.',
      });
      return;
    }
    if (teacher.requiresPayment && teacher.paymentStatus !== 'approved') {
      res.status(403).json({
        code: 'PAYMENT_PENDING_APPROVAL',
        error: 'El pago por Yape está pendiente de confirmación por el Administrador.',
      });
      return;
    }
    if (payload.deviceType && payload.deviceId) {
      const slot = teacher.devices[payload.deviceType];
      if (!slot || slot.deviceId !== payload.deviceId) {
        res.status(401).json({
          code: 'DEVICE_UNLINKED',
          error: 'Este dispositivo fue desvinculado o reemplazado por el Administrador. Inicia sesión nuevamente.',
        });
        return;
      }
    }
    req.teacherRecord = teacher;
  }

  req.authPayload = payload;
  next();
}

function requireAdmin(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  requireAuth(req, res, () => {
    if (!req.authPayload || req.authPayload.role !== 'admin') {
      res.status(403).json({error: 'Solo el Administrador puede realizar esta acción.'});
      return;
    }
    next();
  });
}

async function createServer() {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), geolocation=(), microphone=(self)');
    next();
  });
  app.use('/api/robot/transcribe', express.json({limit: '4mb'}));
  app.use('/api/robot/chat/stream', express.json({limit: '8mb'}));
  app.use('/api/robot/chat', express.json({limit: '8mb'}));
  app.use('/api/robot/generate-visual', express.json({limit: '2mb'}));
  app.use('/api/payments/yape', express.json({limit: '4mb'}));
  app.use('/api/admin/yape-qr', express.json({limit: '2mb'}));
  app.use(express.json({limit: '512kb'}));

  app.get('/robots.txt', (req, res) => {
    const origin = resolvePublicOrigin(req);
    res.type('text/plain; charset=utf-8').send(
      `User-agent: *\nAllow: /\nDisallow: /api/\n\nSitemap: ${origin}/sitemap.xml\n`
    );
  });

  app.get('/sitemap.xml', (req, res) => {
    const origin = resolvePublicOrigin(req);
    const lastmod = new Date().toISOString().slice(0, 10);
    res.type('application/xml; charset=utf-8').send(
      `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <url>\n    <loc>${origin}/</loc>\n    <lastmod>${lastmod}</lastmod>\n    <changefreq>weekly</changefreq>\n    <priority>1.0</priority>\n  </url>\n</urlset>\n`
    );
  });

  app.get('/api/health', (_req, res) => {
    res.json({ok: true, service: 'kipuia-cnpie-security'});
  });

  app.get('/api/auth/bootstrap-status', (_req, res) => {
    const envPass = getEnvAdminPasscode();
    const envAdminPasscodeActive = envPass.length > 0;
    const requiresAdminSetup = !envAdminPasscodeActive && store.adminCredential === null;
    res.json({
      requiresAdminSetup,
      envAdminPasscodeActive,
      adminUsername: ADMIN_USERNAME,
      yape: getYapePublicConfig(),
    });
  });

  app.post('/api/auth/setup-admin', (req, res) => {
    const envPass = getEnvAdminPasscode();
    if (envPass.length > 0) {
      res.status(409).json({
        error: 'La clave de Administrador ya está configurada mediante variables de entorno.',
      });
      return;
    }
    if (store.adminCredential !== null) {
      res.status(409).json({
        error: 'El Administrador inicial ya fue configurado en este servidor.',
      });
      return;
    }

    const password = sanitizeString(req.body?.password, 100);
    if (password.length < 6) {
      res.status(400).json({
        error: 'La contraseña del Administrador debe tener al menos 6 caracteres.',
      });
      return;
    }

    store.adminCredential = hashPasswordScrypt(password);
    appendSecurityLog({
      kind: 'admin_claimed',
      actor: ADMIN_USERNAME,
      ip: getClientIp(req),
      detail: 'Se configuró la contraseña inicial del Administrador de forma segura.',
    });
    saveStore(store);

    const token = signSessionToken({
      role: 'admin',
      username: ADMIN_USERNAME,
    });

    res.status(201).json({
      token,
      user: {
        role: 'admin',
        username: ADMIN_USERNAME,
        displayName: `${ADMIN_USERNAME} (Administrador)`,
        permissions: DEFAULT_PERMISSIONS,
        paymentStatus: 'not_required',
      },
    });
  });

  app.post('/api/auth/login', (req, res) => {
    const username = sanitizeString(req.body?.username, 60);
    const password = sanitizeString(req.body?.password, 120);
    const deviceId = sanitizeString(req.body?.deviceId, 90);
    const rawDeviceType = req.body?.deviceType;
    const deviceType: DeviceType = isValidDeviceType(rawDeviceType) ? rawDeviceType : 'laptop';
    const deviceLabel =
      sanitizeString(req.body?.deviceLabel, 80) || `${getDeviceTypeLabel(deviceType)} Web`;
    const uaSummary = sanitizeString(req.headers['user-agent'], 120);
    const ip = getClientIp(req);

    if (!username || !password) {
      res.status(400).json({error: 'Ingresa tu usuario y contraseña para continuar.'});
      return;
    }

    const rateKey = `${ip}::${username.toLowerCase()}`;
    if (isLoginRateLimited(rateKey)) {
      res.status(429).json({
        error:
          'Demasiados intentos fallidos desde este equipo. Espera 5 minutos antes de intentar nuevamente.',
      });
      return;
    }

    // 1. Autenticación de Administrador
    if (isReservedAdminUsername(username)) {
      const envPass = getEnvAdminPasscode();
      let ok = false;
      if (envPass.length > 0) {
        ok = verifyConstantTimeString(password, envPass);
      } else if (store.adminCredential !== null) {
        ok = verifyPasswordScrypt(password, store.adminCredential);
      } else {
        res.status(409).json({
          code: 'ADMIN_SETUP_REQUIRED',
          error: 'Primero configura la contraseña inicial del Administrador.',
        });
        return;
      }

      if (!ok) {
        recordFailedLoginAttempt(rateKey);
        appendSecurityLog({
          kind: 'login_failed',
          actor: ADMIN_USERNAME,
          deviceType,
          deviceLabel,
          ip,
          detail: 'Intento fallido de inicio de sesión como Administrador.',
          unreadForAdmin: true,
        });
        saveStore(store);
        res.status(401).json({
          error:
            envPass.length > 0
              ? 'Contraseña de Administrador incorrecta. La clave activa proviene de la variable ADMIN_PASSCODE en Settings → Secrets de AI Studio.'
              : 'Contraseña de Administrador incorrecta.',
        });
        return;
      }

      clearFailedLoginAttempts(rateKey);
      appendSecurityLog({
        kind: 'login_success',
        actor: ADMIN_USERNAME,
        deviceType,
        deviceLabel,
        ip,
        detail: `Inicio de sesión de Administrador (${ADMIN_USERNAME}) desde ${deviceLabel}.`,
      });
      saveStore(store);

      const unreadAlertsCount = store.logs.filter((l) => l.unreadForAdmin).length;
      const token = signSessionToken({
        role: 'admin',
        username: ADMIN_USERNAME,
        deviceId: deviceId || undefined,
        deviceType,
      });

      res.json({
        token,
        user: {
          role: 'admin',
          username: ADMIN_USERNAME,
          displayName: `${ADMIN_USERNAME} (Administrador)`,
          permissions: DEFAULT_PERMISSIONS,
          paymentStatus: 'not_required',
          deviceType,
          unreadAlertsCount,
        },
      });
      return;
    }

    // 2. Autenticación de Docente registrado
    const teacher = store.teachers.find(
      (t) => t.username.trim().toLowerCase() === username.toLowerCase()
    );

    if (!teacher || !verifyPasswordScrypt(password, teacher.password)) {
      recordFailedLoginAttempt(rateKey);
      appendSecurityLog({
        kind: 'login_failed',
        actor: username,
        targetUser: teacher ? teacher.username : username,
        deviceType,
        deviceLabel,
        ip,
        detail: teacher
          ? `Contraseña incorrecta para la cuenta docente "${teacher.username}".`
          : `Intento de acceso con usuario desconocido "${username}".`,
        unreadForAdmin: Boolean(teacher),
      });
      saveStore(store);
      res.status(401).json({
        error: 'Usuario o contraseña incorrectos. Solicita tu cuenta al Administrador.',
      });
      return;
    }

    if (!teacher.active) {
      appendSecurityLog({
        kind: 'login_failed',
        actor: teacher.username,
        targetUser: teacher.username,
        deviceType,
        deviceLabel,
        ip,
        detail: `Acceso denegado: la cuenta "${teacher.username}" se encuentra desactivada.`,
        unreadForAdmin: true,
      });
      saveStore(store);
      res.status(403).json({
        code: 'ACCOUNT_SUSPENDED',
        error: 'Tu cuenta docente está desactivada. Comunícate con el Administrador.',
      });
      return;
    }

    if (teacher.requiresPayment && teacher.paymentStatus !== 'approved') {
      appendSecurityLog({
        kind: 'login_failed',
        actor: teacher.username,
        targetUser: teacher.username,
        deviceType,
        deviceLabel,
        ip,
        detail: `Acceso bloqueado para "${teacher.username}": pago por Yape aún no confirmado (${teacher.paymentStatus}).`,
      });
      saveStore(store);
      res.status(403).json({
        code: 'PAYMENT_PENDING_APPROVAL',
        paymentStatus: teacher.paymentStatus,
        error:
          teacher.paymentStatus === 'pending_review'
            ? 'Tu pago por Yape está pendiente de verificación por el Administrador. Aún no se ha habilitado el acceso.'
            : teacher.paymentStatus === 'rejected'
            ? 'Tu comprobante de pago por Yape fue observado o rechazado. Registra un nuevo código válido para revisión.'
            : 'Esta cuenta requiere confirmación de pago por Yape por parte del Administrador antes de habilitar el acceso.',
      });
      return;
    }

    // 3. Validación estricta de Límite de Dispositivos (máx. 1 Laptop, 1 Tablet, 1 Celular)
    if (!deviceId || deviceId.length < 8) {
      res.status(400).json({error: 'No se pudo identificar el dispositivo actual.'});
      return;
    }

    const nowIso = new Date().toISOString();
    const existingSlot = teacher.devices[deviceType];

    if (existingSlot && existingSlot.deviceId !== deviceId) {
      appendSecurityLog({
        kind: 'blocked_device_limit',
        actor: teacher.username,
        targetUser: teacher.username,
        deviceType,
        deviceId,
        deviceLabel,
        ip,
        detail: `Bloqueado intento desde una segunda ${getDeviceTypeLabel(
          deviceType
        )} (${deviceLabel}). Ya tiene registrada: ${existingSlot.label}.`,
        unreadForAdmin: true,
      });
      saveStore(store);
      res.status(403).json({
        code: 'DEVICE_LIMIT_BLOCKED',
        deviceType,
        registeredDevice: {
          label: existingSlot.label,
          firstSeenAt: existingSlot.firstSeenAt,
          lastLoginAt: existingSlot.lastLoginAt,
        },
        error: `Acceso bloqueado: ya registraste una ${getDeviceTypeLabel(
          deviceType
        )} ("${existingSlot.label}"). Solo se permite 1 laptop, 1 tablet y 1 celular por docente. Se notificó automáticamente al Administrador para restablecer o reemplazar el dispositivo.`,
      });
      return;
    }

    clearFailedLoginAttempts(rateKey);
    teacher.devices[deviceType] = {
      deviceId,
      deviceType,
      label: deviceLabel,
      firstSeenAt: existingSlot?.firstSeenAt || nowIso,
      lastLoginAt: nowIso,
      userAgentSummary: uaSummary,
    };
    teacher.lastLoginAt = nowIso;

    appendSecurityLog({
      kind: 'login_success',
      actor: teacher.username,
      targetUser: teacher.username,
      deviceType,
      deviceId,
      deviceLabel,
      ip,
      detail: existingSlot
        ? `Inicio de sesión autorizado en ${deviceLabel}.`
        : `Dispositivo vinculado automáticamente (${getDeviceTypeLabel(deviceType)}): ${deviceLabel}.`,
    });
    saveStore(store);

    const token = signSessionToken({
      role: 'teacher',
      username: teacher.username,
      teacherId: teacher.id,
      deviceId,
      deviceType,
    });

    res.json({
      token,
      user: {
        role: 'teacher',
        id: teacher.id,
        username: teacher.username,
        displayName: teacher.fullName || teacher.username,
        gender: normalizeTeacherGender(teacher.gender),
        permissions: teacher.permissions,
        paymentStatus: teacher.paymentStatus,
        devices: teacher.devices,
        deviceType,
      },
    });
  });

  app.get('/api/auth/session', requireAuth, (req: AuthenticatedRequest, res) => {
    const payload = req.authPayload!;
    if (payload.role === 'admin') {
      const unreadAlertsCount = store.logs.filter((l) => l.unreadForAdmin).length;
      res.json({
        user: {
          role: 'admin',
          username: ADMIN_USERNAME,
          displayName: `${ADMIN_USERNAME} (Administrador)`,
          gender: 'm',
          permissions: DEFAULT_PERMISSIONS,
          paymentStatus: 'not_required',
          deviceType: payload.deviceType || 'laptop',
          unreadAlertsCount,
        },
      });
      return;
    }
    const teacher = req.teacherRecord!;
    res.json({
      user: {
        role: 'teacher',
        id: teacher.id,
        username: teacher.username,
        displayName: teacher.fullName || teacher.username,
        gender: normalizeTeacherGender(teacher.gender),
        permissions: teacher.permissions,
        paymentStatus: teacher.paymentStatus,
        devices: teacher.devices,
        deviceType: payload.deviceType || 'laptop',
      },
    });
  });

  app.post('/api/auth/logout', (_req, res) => {
    res.json({ok: true});
  });

  // Análisis rápido de captura Yape para autocompletar operación, monto y validar destinatario
  app.post('/api/payments/yape/analyze-voucher', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({error: 'Demasiadas consultas seguidas. Espera un momento e intenta de nuevo.'});
      return;
    }

    const parsedImage = parseSafeImageDataUrl(req.body?.voucherDataUrl, 2_600_000);
    if (!parsedImage) {
      res.status(400).json({
        error: 'Adjunta una imagen válida del comprobante Yape (JPG, PNG o WEBP, máximo 2 MB).',
      });
      return;
    }

    const analysis = await analyzeYapeVoucherWithGemini(parsedImage.mimeType, parsedImage.base64);
    if (!analysis) {
      res.status(503).json({
        error:
          'No se pudo leer automáticamente la captura en este momento. Puedes ingresar el código de operación y monto manualmente.',
      });
      return;
    }

    res.json({ok: true, analysis});
  });

  // Registro de pago por Yape: crea o vincula cuenta docente, verifica comprobante automáticamente si es válido y emite acceso inmediato
  app.post('/api/payments/yape', async (req, res) => {
    const ip = getClientIp(req);
    const username = sanitizeString(req.body?.username, 50);
    const fullName = sanitizeString(req.body?.fullName, 100);
    const password = sanitizeString(req.body?.password, 100);
    const phone = sanitizeString(req.body?.phone, 20);
    const operationCode = sanitizeString(req.body?.operationCode, 32).replace(/\s+/g, '').toUpperCase();
    const notes = sanitizeString(req.body?.notes, 200);
    const rawAmount = Number(req.body?.amountSoles);
    const amountSoles =
      Number.isFinite(rawAmount) && rawAmount > 0 ? Math.round(rawAmount * 100) / 100 : 0;

    const deviceId = sanitizeString(req.body?.deviceId, 90);
    const rawDeviceType = req.body?.deviceType;
    const deviceType: DeviceType = isValidDeviceType(rawDeviceType) ? rawDeviceType : 'laptop';
    const deviceLabel =
      sanitizeString(req.body?.deviceLabel, 80) || `${getDeviceTypeLabel(deviceType)} Web`;
    const uaSummary = sanitizeString(req.headers['user-agent'], 120);

    if (!username || username.length < 3 || !/^[a-zA-Z0-9._-]+$/.test(username)) {
      res.status(400).json({
        error:
          'Ingresa un usuario docente válido (mínimo 3 caracteres: letras, números, punto, guion o guion bajo).',
      });
      return;
    }
    if (isReservedAdminUsername(username)) {
      res.status(400).json({error: `El usuario Administrador (${ADMIN_USERNAME}) no requiere registro de pago.`});
      return;
    }
    if (!operationCode || !/^[A-Z0-9-]{4,30}$/.test(operationCode)) {
      res.status(400).json({
        error: 'Ingresa un código de operación Yape válido (4 a 30 caracteres alfanuméricos).',
      });
      return;
    }
    if (amountSoles <= 0) {
      res.status(400).json({error: 'Ingresa un monto pagado mayor a S/ 0.00.'});
      return;
    }

    const normSubmittedCode = normalizeOpCodeForMatch(operationCode);
    const duplicateOp = store.payments.some(
      (p) =>
        p.status !== 'rejected' &&
        (p.operationCode.toUpperCase() === operationCode ||
          (normSubmittedCode.length >= 4 && normalizeOpCodeForMatch(p.operationCode) === normSubmittedCode))
    );
    if (duplicateOp) {
      res.status(409).json({
        error:
          'Este código de operación Yape ya fue registrado previamente y se encuentra en revisión o aprobado.',
      });
      return;
    }

    let matchedTeacher = store.teachers.find(
      (t) => t.username.toLowerCase() === username.toLowerCase()
    );
    let createdNewTeacher = false;
    let passwordVerifiedForAutoLogin = false;

    if (!matchedTeacher) {
      if (!password || password.length < 4) {
        res.status(400).json({
          error:
            'Crea una contraseña de acceso (mínimo 4 caracteres) para activar tu cuenta docente al confirmar el pago.',
        });
        return;
      }
    } else if (password) {
      if (!verifyPasswordScrypt(password, matchedTeacher.password)) {
        res.status(401).json({
          error:
            'Este usuario docente ya existe y la contraseña ingresada no coincide. Verifica tu clave o deja la clave vacía si solo vas a registrar el pago.',
        });
        return;
      }
      passwordVerifiedForAutoLogin = true;
    }

    const parsedVoucher = req.body?.voucherDataUrl
      ? parseSafeImageDataUrl(req.body.voucherDataUrl, 2_600_000)
      : null;

    if (req.body?.voucherDataUrl && !parsedVoucher) {
      res.status(400).json({
        error: 'Formato de captura inválido. Adjunta una imagen JPG, PNG o WEBP (máximo 2 MB).',
      });
      return;
    }

    let voucherAnalysis: VoucherAnalysisResult | null = null;
    if (parsedVoucher) {
      voucherAnalysis = await analyzeYapeVoucherWithGemini(parsedVoucher.mimeType, parsedVoucher.base64);
    }

    const normVoucherCode = voucherAnalysis?.operationCode
      ? normalizeOpCodeForMatch(voucherAnalysis.operationCode)
      : '';
    const codeMatchesVoucher = Boolean(
      normVoucherCode &&
        normSubmittedCode &&
        (normVoucherCode === normSubmittedCode ||
          normVoucherCode.includes(normSubmittedCode) ||
          normSubmittedCode.includes(normVoucherCode))
    );
    const amountMatchesVoucher = Boolean(
      voucherAnalysis &&
        voucherAnalysis.amountSoles >= 1 &&
        Math.abs(voucherAnalysis.amountSoles - amountSoles) <= 0.5
    );
    const autoVerifiedByVoucher = Boolean(
      voucherAnalysis &&
        voucherAnalysis.isYapeReceipt &&
        voucherAnalysis.matchesOfficialReceiver &&
        voucherAnalysis.confidence !== 'low' &&
        codeMatchesVoucher &&
        amountMatchesVoucher
    );

    const nowIso = new Date().toISOString();

    if (!matchedTeacher) {
      matchedTeacher = {
        id: `doc_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`,
        fullName: fullName || voucherAnalysis?.senderName || username,
        username,
        password: hashPasswordScrypt(password),
        active: true,
        requiresPayment: true,
        paymentStatus: autoVerifiedByVoucher ? 'approved' : 'pending_review',
        permissions: {...DEFAULT_PERMISSIONS},
        devices: {},
        createdAt: nowIso,
      };
      store.teachers = [matchedTeacher, ...store.teachers];
      createdNewTeacher = true;
      passwordVerifiedForAutoLogin = true;
      appendSecurityLog({
        kind: 'account_created',
        actor: username,
        targetUser: matchedTeacher.username,
        ip,
        detail: `Cuenta docente "${matchedTeacher.username}" pre-registrada mediante flujo de pago Yape.`,
      });
    } else if (autoVerifiedByVoucher) {
      matchedTeacher.paymentStatus = 'approved';
      matchedTeacher.active = true;
    } else if (matchedTeacher.paymentStatus !== 'approved') {
      matchedTeacher.paymentStatus = 'pending_review';
    }

    const voucherPreviewDataUrl =
      parsedVoucher && parsedVoucher.dataUrl.length <= 750_000 ? parsedVoucher.dataUrl : undefined;

    const aiAuditSummary = voucherAnalysis
      ? `${voucherAnalysis.summary}${
          voucherAnalysis.receiverName ? ` · Receptor: ${voucherAnalysis.receiverName}` : ''
        }${voucherAnalysis.dateTimeText ? ` · Fecha: ${voucherAnalysis.dateTimeText}` : ''}`
      : parsedVoucher
      ? 'Captura adjunta para revisión visual en Auditoría de Pagos.'
      : undefined;

    const record: YapePaymentRecord = {
      id: `yap_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`,
      teacherId: matchedTeacher.id,
      username: matchedTeacher.username,
      fullName: fullName || matchedTeacher.fullName || voucherAnalysis?.senderName || username,
      phone: phone || undefined,
      operationCode,
      amountSoles,
      notes: notes || undefined,
      status: autoVerifiedByVoucher ? 'approved' : 'pending_review',
      verificationMethod: autoVerifiedByVoucher ? 'ai_voucher' : 'manual_admin',
      voucherPreviewDataUrl,
      aiAuditSummary,
      submittedAt: nowIso,
      ...(autoVerifiedByVoucher
        ? {
            reviewedAt: nowIso,
            reviewedBy: 'VERIFICACION_COMPROBANTE_YAPE',
            reviewNote:
              'Comprobante Yape verificado automáticamente (receptor, monto y código de operación confirmados).',
          }
        : {}),
    };

    store.payments = [record, ...store.payments].slice(0, 500);

    appendSecurityLog({
      kind: autoVerifiedByVoucher ? 'yape_approved' : 'yape_submitted',
      actor: record.username,
      targetUser: record.username,
      ip,
      detail: autoVerifiedByVoucher
        ? `Pago Yape "${record.operationCode}" (S/ ${record.amountSoles.toFixed(
            2
          )}) VERIFICADO AUTOMÁTICAMENTE por comprobante para ${record.fullName}. Acceso habilitado.`
        : `Código Yape "${record.operationCode}" (S/ ${record.amountSoles.toFixed(
            2
          )}) enviado por ${record.fullName}. Estado: Pendiente de revisión por el Administrador.`,
      unreadForAdmin: true,
    });

    // Si quedó aprobado de inmediato y envió su dispositivo + credenciales válidas, emitir sesión inmediata
    let session: {token: string; user: Record<string, unknown>} | undefined;
    if (
      record.status === 'approved' &&
      passwordVerifiedForAutoLogin &&
      deviceId &&
      deviceId.length >= 8
    ) {
      const existingSlot = matchedTeacher.devices[deviceType];
      if (!existingSlot || existingSlot.deviceId === deviceId) {
        matchedTeacher.devices[deviceType] = {
          deviceId,
          deviceType,
          label: deviceLabel,
          firstSeenAt: existingSlot?.firstSeenAt || nowIso,
          lastLoginAt: nowIso,
          userAgentSummary: uaSummary,
        };
        matchedTeacher.lastLoginAt = nowIso;
        const token = signSessionToken({
          role: 'teacher',
          username: matchedTeacher.username,
          teacherId: matchedTeacher.id,
          deviceId,
          deviceType,
        });
        session = {
          token,
          user: {
            role: 'teacher',
            id: matchedTeacher.id,
            username: matchedTeacher.username,
            displayName: matchedTeacher.fullName || matchedTeacher.username,
            gender: normalizeTeacherGender(matchedTeacher.gender),
            permissions: matchedTeacher.permissions,
            paymentStatus: matchedTeacher.paymentStatus,
            devices: matchedTeacher.devices,
            deviceType,
          },
        };
      }
    }

    saveStore(store);

    const alertResult = await dispatchAdminYapeAlert(record);
    const {whatsappAlertUrl, smsAlertUrl} = buildYapeAlertUrls(record);
    const yapeConfig = getYapePublicConfig();

    res.status(201).json({
      payment: record,
      yape: yapeConfig,
      alertResult,
      whatsappAlertUrl,
      smsAlertUrl,
      approvedImmediately: record.status === 'approved',
      createdNewTeacher,
      session,
      message:
        record.status === 'approved'
          ? `¡Pago Yape confirmado automáticamente (${record.operationCode})! Tu cuenta docente "${matchedTeacher.username}" ya está habilitada.`
          : alertResult.dispatched
          ? `Código registrado y alerta automática enviada al ${YAPE_RECEIVER_NUMBER}. Tu acceso se habilitará en cuanto se confirme el abono.`
          : voucherAnalysis && !autoVerifiedByVoucher
          ? `Pago registrado como PENDIENTE DE REVISIÓN porque la captura no confirmó todos los datos del receptor (${YAPE_RECEIVER_NUMBER}). Envía tu alerta al ${YAPE_RECEIVER_NUMBER} para aprobación inmediata.`
          : `Código registrado como PENDIENTE DE REVISIÓN. Envía tu alerta por WhatsApp al ${YAPE_RECEIVER_NUMBER} o espera la validación del Administrador.`,
    });
  });

  // Webhook autenticado para confirmación automática desde pasarela autorizada o puente en el celular 991975570
  app.post('/api/payments/yape/webhook', (req, res) => {
    const secret = getPaymentWebhookSecret();
    if (!secret) {
      res.status(503).json({
        error:
          'La verificación automática por webhook no está configurada (falta PAYMENT_WEBHOOK_SECRET en el servidor).',
      });
      return;
    }

    const headerSecret = sanitizeString(req.headers['x-webhook-secret'], 200);
    const bearer = (req.headers.authorization || '').startsWith('Bearer ')
      ? sanitizeString(req.headers.authorization?.slice('Bearer '.length), 200)
      : '';
    const provided = headerSecret || bearer;

    if (!provided || !verifyConstantTimeString(provided, secret)) {
      res.status(401).json({error: 'Firma o secreto de webhook inválido.'});
      return;
    }

    const notificationText = sanitizeString(req.body?.notificationText, 500);
    let operationCode = sanitizeString(req.body?.operationCode, 32).toUpperCase();
    let amountSoles = Number(req.body?.amountSoles);

    if ((!Number.isFinite(amountSoles) || amountSoles <= 0) && notificationText) {
      const amountMatch = notificationText.match(/S\/\s*([0-9]+(?:\.[0-9]{1,2})?)/i);
      if (amountMatch) {
        amountSoles = Number(amountMatch[1]);
      }
    }
    if (!operationCode && notificationText) {
      const codeMatch = notificationText.match(/(?:operaci[oó]n|c[oó]digo|op\.?)\s*[:#-]?\s*([A-Z0-9-]{4,24})/i);
      if (codeMatch) {
        operationCode = codeMatch[1].toUpperCase();
      }
    }

    const usernameHint = sanitizeString(req.body?.username, 60);
    const nowIso = new Date().toISOString();

    let payment = operationCode
      ? store.payments.find(
          (p) => p.operationCode.toUpperCase() === operationCode && p.status === 'pending_review'
        )
      : undefined;

    if (!payment && usernameHint) {
      payment = store.payments.find(
        (p) =>
          p.username.toLowerCase() === usernameHint.toLowerCase() && p.status === 'pending_review'
      );
    }

    if (!payment) {
      res.status(404).json({
        ok: false,
        error: 'No se encontró un pago pendiente de revisión que coincida con la notificación recibida.',
      });
      return;
    }

    if (
      Number.isFinite(amountSoles) &&
      amountSoles > 0 &&
      Math.abs(amountSoles - payment.amountSoles) > 0.01
    ) {
      res.status(409).json({
        ok: false,
        error: `El monto verificado (S/ ${amountSoles.toFixed(2)}) no coincide con el monto registrado (S/ ${payment.amountSoles.toFixed(2)}).`,
      });
      return;
    }

    payment.status = 'approved';
    payment.verificationMethod = 'webhook';
    payment.reviewedAt = nowIso;
    payment.reviewedBy = 'YAPE_WEBHOOK_AUTORIZADO';
    payment.reviewNote = `Confirmado automáticamente vía receptor ${YAPE_RECEIVER_NUMBER}.`;

    store.logs = store.logs.map((l) =>
      l.kind === 'yape_submitted' && l.targetUser === payment!.username
        ? {...l, unreadForAdmin: false}
        : l
    );

    const linkedTeacher = store.teachers.find(
      (t) =>
        (payment!.teacherId && t.id === payment!.teacherId) ||
        t.username.toLowerCase() === payment!.username.toLowerCase()
    );

    if (linkedTeacher) {
      linkedTeacher.paymentStatus = 'approved';
      linkedTeacher.active = true;
      payment.teacherId = linkedTeacher.id;
    }

    appendSecurityLog({
      kind: 'yape_approved',
      actor: 'YAPE_WEBHOOK_AUTORIZADO',
      targetUser: payment.username,
      ip: getClientIp(req),
      detail: `Pago Yape "${payment.operationCode}" (S/ ${payment.amountSoles.toFixed(
        2
      )}) verificado automáticamente por webhook autorizado para "${payment.username}".`,
    });
    saveStore(store);

    res.json({
      ok: true,
      payment,
      teacherEnabled: Boolean(linkedTeacher),
    });
  });

  app.get('/api/payments/yape/status', (req, res) => {
    const username = sanitizeString(req.query.username, 60);
    const operationCode = sanitizeString(req.query.operationCode, 32).toUpperCase();
    if (!username && !operationCode) {
      res.status(400).json({error: 'Indica usuario o código de operación.'});
      return;
    }

    const found = store.payments.find(
      (p) =>
        (operationCode && p.operationCode.toUpperCase() === operationCode) ||
        (username && p.username.toLowerCase() === username.toLowerCase())
    );

    if (!found) {
      res.json({status: 'not_found', accountEnabled: false});
      return;
    }

    const linkedTeacher = store.teachers.find(
      (t) =>
        (found.teacherId && t.id === found.teacherId) ||
        t.username.toLowerCase() === found.username.toLowerCase()
    );
    const accountEnabled = Boolean(
      found.status === 'approved' &&
        linkedTeacher &&
        linkedTeacher.active &&
        (!linkedTeacher.requiresPayment || linkedTeacher.paymentStatus === 'approved')
    );

    res.json({
      status: found.status,
      operationCode: found.operationCode,
      username: found.username,
      accountEnabled,
      submittedAt: found.submittedAt,
      reviewedAt: found.reviewedAt || null,
      reviewNote: found.reviewNote || null,
    });
  });

  // Panel de Administrador
  app.get('/api/admin/overview', requireAdmin, (_req, res) => {
    const envPass = getEnvAdminPasscode();
    res.json({
      teachers: store.teachers.map(toTeacherSummary),
      payments: store.payments,
      logs: store.logs,
      unreadAlertsCount: store.logs.filter((l) => l.unreadForAdmin).length,
      canChangeAdminPassword: envPass.length === 0,
      yape: getYapePublicConfig(),
    });
  });

  app.post('/api/admin/teachers', requireAdmin, (req, res) => {
    const fullName = sanitizeString(req.body?.fullName, 100);
    const username = sanitizeString(req.body?.username, 50);
    const gender = normalizeTeacherGender(req.body?.gender);
    const password = sanitizeString(req.body?.password, 100);
    const requiresPayment = Boolean(req.body?.requiresPayment);
    const requestedPaymentStatus: TeacherPaymentStatus = requiresPayment
      ? req.body?.paymentStatus === 'approved'
        ? 'approved'
        : 'pending_review'
      : 'not_required';
    const permissions = normalizePermissions(req.body?.permissions);

    if (!username || username.length < 3 || !/^[a-zA-Z0-9._-]+$/.test(username)) {
      res.status(400).json({
        error:
          'El usuario debe tener al menos 3 caracteres (letras, números, punto, guion o guion bajo).',
      });
      return;
    }
    if (isReservedAdminUsername(username)) {
      res.status(400).json({error: `El usuario "${username}" está reservado para el Administrador.`});
      return;
    }
    if (!password || password.length < 4) {
      res.status(400).json({error: 'La contraseña debe tener al menos 4 caracteres.'});
      return;
    }

    const exists = store.teachers.some(
      (t) => t.username.toLowerCase() === username.toLowerCase()
    );
    if (exists) {
      res.status(409).json({error: `El usuario "${username}" ya existe.`});
      return;
    }

    const teacher: StoredTeacher = {
      id: `doc_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`,
      fullName: fullName || username,
      username,
      gender,
      password: hashPasswordScrypt(password),
      active: true,
      requiresPayment,
      paymentStatus: requestedPaymentStatus,
      permissions,
      devices: {},
      createdAt: new Date().toISOString(),
    };

    store.teachers = [teacher, ...store.teachers];
    appendSecurityLog({
      kind: 'account_created',
      actor: 'ADMIN',
      targetUser: teacher.username,
      ip: getClientIp(req),
      detail: `Cuenta docente creada para ${teacher.fullName} (@${teacher.username}).`,
    });
    saveStore(store);

    res.status(201).json({
      teacher: toTeacherSummary(teacher),
      deliveredPassword: password,
    });
  });

  app.patch('/api/admin/teachers/:id', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const teacher = store.teachers.find((t) => t.id === id);
    if (!teacher) {
      res.status(404).json({error: 'Docente no encontrado.'});
      return;
    }

    const changes: string[] = [];
    if (typeof req.body?.fullName === 'string' && req.body.fullName.trim()) {
      teacher.fullName = sanitizeString(req.body.fullName, 100);
      changes.push('nombre');
    }
    if (typeof req.body?.gender === 'string') {
      teacher.gender = normalizeTeacherGender(req.body.gender);
      changes.push('trato/género');
    }
    if (typeof req.body?.active === 'boolean' && req.body.active !== teacher.active) {
      teacher.active = req.body.active;
      changes.push(teacher.active ? 'cuenta activada' : 'cuenta suspendida');
    }
    if (typeof req.body?.requiresPayment === 'boolean') {
      teacher.requiresPayment = req.body.requiresPayment;
      if (!teacher.requiresPayment) {
        teacher.paymentStatus = 'not_required';
      } else if (teacher.paymentStatus === 'not_required') {
        teacher.paymentStatus = 'pending_review';
      }
      changes.push(
        teacher.requiresPayment ? 'requiere confirmación Yape' : 'exonerado de confirmación Yape'
      );
    }
    if (
      typeof req.body?.paymentStatus === 'string' &&
      ['not_required', 'pending_review', 'approved', 'rejected'].includes(req.body.paymentStatus)
    ) {
      teacher.paymentStatus = req.body.paymentStatus as TeacherPaymentStatus;
      changes.push(`estado pago: ${teacher.paymentStatus}`);
    }
    if (req.body?.permissions && typeof req.body.permissions === 'object') {
      teacher.permissions = normalizePermissions(req.body.permissions);
      changes.push('permisos de herramientas actualizados');
    }

    appendSecurityLog({
      kind: req.body?.permissions ? 'permissions_changed' : 'account_updated',
      actor: 'ADMIN',
      targetUser: teacher.username,
      ip: getClientIp(req),
      detail: `Cambios en "${teacher.username}": ${changes.join(', ') || 'actualización general'}.`,
    });
    saveStore(store);

    res.json({teacher: toTeacherSummary(teacher)});
  });

  app.post('/api/admin/teachers/:id/reset-password', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const teacher = store.teachers.find((t) => t.id === id);
    if (!teacher) {
      res.status(404).json({error: 'Docente no encontrado.'});
      return;
    }
    const newPassword = sanitizeString(req.body?.newPassword, 100);
    if (!newPassword || newPassword.length < 4) {
      res.status(400).json({error: 'La nueva contraseña debe tener al menos 4 caracteres.'});
      return;
    }

    teacher.password = hashPasswordScrypt(newPassword);
    appendSecurityLog({
      kind: 'password_reset',
      actor: 'ADMIN',
      targetUser: teacher.username,
      ip: getClientIp(req),
      detail: `El Administrador restableció la contraseña de "${teacher.username}".`,
    });
    saveStore(store);

    res.json({
      teacher: toTeacherSummary(teacher),
      deliveredPassword: newPassword,
    });
  });

  app.delete('/api/admin/teachers/:id', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const idx = store.teachers.findIndex((t) => t.id === id);
    if (idx === -1) {
      res.status(404).json({error: 'Docente no encontrado.'});
      return;
    }
    const [removed] = store.teachers.splice(idx, 1);
    appendSecurityLog({
      kind: 'account_updated',
      actor: 'ADMIN',
      targetUser: removed.username,
      ip: getClientIp(req),
      detail: `Cuenta docente "${removed.username}" eliminada del registro.`,
    });
    saveStore(store);
    res.json({ok: true});
  });

  app.post('/api/admin/teachers/:id/devices/unlink', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const teacher = store.teachers.find((t) => t.id === id);
    if (!teacher) {
      res.status(404).json({error: 'Docente no encontrado.'});
      return;
    }

    const slot = req.body?.deviceType;
    if (slot === 'all') {
      teacher.devices = {};
      appendSecurityLog({
        kind: 'devices_reset',
        actor: 'ADMIN',
        targetUser: teacher.username,
        ip: getClientIp(req),
        detail: `Se restablecieron todos los dispositivos vinculados de "${teacher.username}".`,
      });
    } else if (isValidDeviceType(slot)) {
      const prev = teacher.devices[slot];
      delete teacher.devices[slot];
      appendSecurityLog({
        kind: 'device_unlinked',
        actor: 'ADMIN',
        targetUser: teacher.username,
        deviceType: slot,
        deviceLabel: prev?.label,
        ip: getClientIp(req),
        detail: `Se desvinculó el dispositivo ${getDeviceTypeLabel(slot)} (${
          prev?.label || 'slot'
        }) de "${teacher.username}".`,
      });
    } else {
      res.status(400).json({error: 'Tipo de dispositivo inválido.'});
      return;
    }

    saveStore(store);
    res.json({teacher: toTeacherSummary(teacher)});
  });

  app.post('/api/admin/teachers/:id/devices/replace', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const teacher = store.teachers.find((t) => t.id === id);
    if (!teacher) {
      res.status(404).json({error: 'Docente no encontrado.'});
      return;
    }

    const deviceType = req.body?.deviceType;
    const deviceId = sanitizeString(req.body?.deviceId, 90);
    const label = sanitizeString(req.body?.label, 80);
    const logId = sanitizeString(req.body?.logId, 80);

    if (!isValidDeviceType(deviceType) || !deviceId || deviceId.length < 8) {
      res.status(400).json({error: 'Datos de dispositivo de reemplazo inválidos.'});
      return;
    }

    const nowIso = new Date().toISOString();
    const prevLabel = teacher.devices[deviceType]?.label || 'Anterior';
    teacher.devices[deviceType] = {
      deviceId,
      deviceType,
      label: label || `${getDeviceTypeLabel(deviceType)} Autorizada`,
      firstSeenAt: nowIso,
      lastLoginAt: nowIso,
      userAgentSummary: 'Autorizado por Administrador',
    };

    if (logId) {
      store.logs = store.logs.map((l) => (l.id === logId ? {...l, unreadForAdmin: false} : l));
    }

    appendSecurityLog({
      kind: 'device_replaced',
      actor: 'ADMIN',
      targetUser: teacher.username,
      deviceType,
      deviceId,
      deviceLabel: label,
      ip: getClientIp(req),
      detail: `Administrador reemplazó ${getDeviceTypeLabel(
        deviceType
      )} de "${teacher.username}" (${prevLabel} → ${label}).`,
    });
    saveStore(store);
    res.json({teacher: toTeacherSummary(teacher)});
  });

  app.post('/api/admin/payments/:id/review', requireAdmin, (req, res) => {
    const id = sanitizeString(req.params.id, 80);
    const payment = store.payments.find((p) => p.id === id);
    if (!payment) {
      res.status(404).json({error: 'Registro de pago no encontrado.'});
      return;
    }

    const decision = req.body?.decision === 'approve' ? 'approve' : req.body?.decision === 'reject' ? 'reject' : null;
    if (!decision) {
      res.status(400).json({error: 'Decisión de revisión inválida.'});
      return;
    }

    const reviewNote = sanitizeString(req.body?.reviewNote, 200);
    const initialPassword = sanitizeString(req.body?.initialPassword, 100);
    const nowIso = new Date().toISOString();

    payment.status = decision === 'approve' ? 'approved' : 'rejected';
    payment.verificationMethod = 'manual_admin';
    payment.reviewedAt = nowIso;
    payment.reviewedBy = 'ADMIN';
    if (reviewNote) payment.reviewNote = reviewNote;

    // Marcar log original como atendido
    store.logs = store.logs.map((l) =>
      l.kind === 'yape_submitted' && l.targetUser === payment.username
        ? {...l, unreadForAdmin: false}
        : l
    );

    let linkedTeacher = store.teachers.find(
      (t) =>
        (payment.teacherId && t.id === payment.teacherId) ||
        t.username.toLowerCase() === payment.username.toLowerCase()
    );

    let createdCredentials: {username: string; password: string} | undefined;

    if (decision === 'approve') {
      if (linkedTeacher) {
        linkedTeacher.paymentStatus = 'approved';
        linkedTeacher.active = true;
        payment.teacherId = linkedTeacher.id;
      } else if (req.body?.createTeacherIfMissing) {
        const pwd =
          initialPassword && initialPassword.length >= 4
            ? initialPassword
            : `DOC-${crypto.randomInt(1000, 9999)}`;
        linkedTeacher = {
          id: `doc_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`,
          fullName: payment.fullName || payment.username,
          username: payment.username,
          password: hashPasswordScrypt(pwd),
          active: true,
          requiresPayment: true,
          paymentStatus: 'approved',
          permissions: {...DEFAULT_PERMISSIONS},
          devices: {},
          createdAt: nowIso,
        };
        store.teachers = [linkedTeacher, ...store.teachers];
        payment.teacherId = linkedTeacher.id;
        createdCredentials = {username: linkedTeacher.username, password: pwd};
      }
    } else if (linkedTeacher) {
      const hasOtherApprovedPayment = store.payments.some(
        (other) =>
          other.id !== payment.id &&
          other.status === 'approved' &&
          ((other.teacherId && other.teacherId === linkedTeacher!.id) ||
            other.username.toLowerCase() === linkedTeacher!.username.toLowerCase())
      );
      if (!hasOtherApprovedPayment) {
        linkedTeacher.paymentStatus = 'rejected';
      }
    }

    appendSecurityLog({
      kind: decision === 'approve' ? 'yape_approved' : 'yape_rejected',
      actor: 'ADMIN',
      targetUser: payment.username,
      ip: getClientIp(req),
      detail:
        decision === 'approve'
          ? `Pago Yape "${payment.operationCode}" (S/ ${payment.amountSoles.toFixed(
              2
            )}) CONFIRMADO para "${payment.username}". Acceso habilitado.`
          : `Pago Yape "${payment.operationCode}" RECHAZADO para "${payment.username}"${
              reviewNote ? `: ${reviewNote}` : '.'
            }`,
    });
    saveStore(store);

    res.json({
      payment,
      teacher: linkedTeacher ? toTeacherSummary(linkedTeacher) : null,
      createdCredentials,
    });
  });

  app.post('/api/admin/yape-qr', requireAdmin, (req, res) => {
    const parsedQr = parseSafeImageDataUrl(req.body?.qrImageDataUrl, 1_500_000);
    if (!parsedQr) {
      res.status(400).json({
        error: 'Imagen de QR Yape inválida. Usa formato JPG, PNG o WEBP (máximo 1 MB).',
      });
      return;
    }
    store.yapeQrDataUrl = parsedQr.dataUrl;
    saveStore(store);
    res.json({ok: true, yape: getYapePublicConfig()});
  });

  app.delete('/api/admin/yape-qr', requireAdmin, (_req, res) => {
    store.yapeQrDataUrl = null;
    saveStore(store);
    res.json({ok: true, yape: getYapePublicConfig()});
  });

  app.post('/api/admin/logs/mark-read', requireAdmin, (_req, res) => {
    store.logs = store.logs.map((l) => (l.unreadForAdmin ? {...l, unreadForAdmin: false} : l));
    saveStore(store);
    res.json({ok: true});
  });

  app.post('/api/admin/change-password', requireAdmin, (req, res) => {
    const envPass = getEnvAdminPasscode();
    if (envPass.length > 0) {
      res.status(409).json({
        error:
          'La clave de Administrador se controla desde la variable de entorno ADMIN_PASSCODE.',
      });
      return;
    }
    const newPassword = sanitizeString(req.body?.newPassword, 100);
    if (newPassword.length < 6) {
      res.status(400).json({error: 'La nueva clave debe tener al menos 6 caracteres.'});
      return;
    }
    store.adminCredential = hashPasswordScrypt(newPassword);
    appendSecurityLog({
      kind: 'admin_password_changed',
      actor: 'ADMIN',
      ip: getClientIp(req),
      detail: 'El Administrador actualizó su contraseña maestra.',
    });
    saveStore(store);
    res.json({ok: true});
  });

  // Asistente Robot Dinámico Conversacional (KIPU): Gemini + Proyecto + Bases 2027 + Internet + Voz TTS
  const validateRobotCallerAccess = (req: Request, res: Response): boolean => {
    const authHeader = req.headers.authorization || '';
    if (!authHeader.startsWith('Bearer ')) {
      // Modo Invitado activo en cliente (sin token de cuenta docente)
      return true;
    }
    const token = authHeader.slice('Bearer '.length).trim();
    const payload = verifySessionToken(token);
    if (!payload) {
      res.status(401).json({error: 'Tu sesión expiró. Vuelve a iniciar sesión para continuar.'});
      return false;
    }
    if (payload.role === 'teacher') {
      const teacher = store.teachers.find((t) => t.id === payload.teacherId);
      if (!teacher || !teacher.active) {
        res.status(403).json({error: 'Cuenta docente desactivada.'});
        return false;
      }
      if (teacher.requiresPayment && teacher.paymentStatus !== 'approved') {
        res.status(403).json({error: 'Pago pendiente de verificación por el Administrador.'});
        return false;
      }
      if (!teacher.permissions.aiAndGenerators) {
        res.status(403).json({
          error:
            'El Administrador deshabilitó las herramientas de asistencia inteligente para tu cuenta.',
        });
        return false;
      }
    }
    return true;
  };

  const buildRobotSystemInstruction = (params: {
    teacherName: string;
    teacherSalutation: string;
    teacherGender: 'f' | 'm';
    activeView: string;
    activePanel?: string;
    projectSummary: string;
    useInternet: boolean;
    webSnippetsText?: string;
    moduleMode: KipuModuleMode;
    reasoningLevel: KipuReasoningLevel;
    memoryNotes?: string[];
    attachmentLabels?: string[];
  }) => {
    const viewContextMap: Record<string, string> = {
      cover: 'Portada de bienvenida KipuIA',
      login: 'Pantalla de Acceso / Registro y Pago Yape',
      reading: 'Modo Lectura del Proyecto CNPIE 2027',
      home: 'Panel de Mis Proyectos CNPIE 2027',
      step1: 'Paso 1: Contexto, IE, Problemática Escolar y Árbol de Problemas',
      step2: 'Paso 2: Formulación de Rubros, Cuadro A, Cuadro B e Instrumentos',
      step3: 'Paso 3: Auditoría Rúbrica Nivel IV y Exportación',
    };

    const kipuPersona =
      params.teacherGender === 'f'
        ? 'Eres KIPU, una asistente personal virtual de inteligencia artificial avanzada y docente peruana experta (con voz y trato femenino) ganadora de concursos CNPIE-FONDEP (https://www.fondep.gob.pe).'
        : 'Eres KIPU, un asistente personal virtual de inteligencia artificial avanzada y docente peruano experto (con voz y trato masculino) ganador de concursos CNPIE-FONDEP (https://www.fondep.gob.pe).';

    const moduleDirectiveMap: Record<KipuModuleMode, string> = {
      dialogue:
        'MODO ACTIVO — CONVERSACIÓN NATURAL Y DIRECCIÓN ÁGIL (Nivel 1): Dialoga con fluidez, claridad y agudeza. Si es una pregunta breve, responde en 45 a 110 palabras directas y sustanciales sin rodeos; si pide redactar, calcular o profundizar, desarrolla por completo. Cierra con una pregunta o siguiente paso estratégico.',
      research:
        'MODO ACTIVO — MOTOR DE INVESTIGACIÓN WEB Y CONTRASTE DE FUENTES (Nivel 2): Prioriza fuentes confiables (FONDEP, MINEDU, UNESCO, INEI, revistas científicas, universidades y normas oficiales). Contrasta datos, fechas y procedencia, diferencia claramente qué proviene de las fuentes encontradas y qué es tu análisis propio, e incluye referencias verificables.',
      logic:
        'MODO ACTIVO — MOTOR DE RAZONAMIENTO LÓGICO, CRÍTICO Y MATEMÁTICO (Nivel 3): Descompón el problema paso a paso. Identifica premisas, contradicciones y sesgos; distingue hechos, hipótesis, opiniones e inferencias; realiza cálculos matemáticos/estadísticos explícitos y verificables; separa síntomas de causas reales; compara alternativas con ventajas, desventajas, riesgos y costos antes de recomendar y definir cómo verificar resultados.',
      analysis:
        'MODO ACTIVO — MOTOR DE ANÁLISIS MULTIMODAL DE DOCUMENTOS, DATOS E IMÁGENES (Nivel 4): Examina minuciosamente el archivo adjunto (PDF, Word, imagen, CSV/tabla o datos) o el contenido presentado. Extrae cifras clave, detecta vacíos, errores metodológicos o inconsistencias, interpreta tablas/gráficos y entrega hallazgos accionables concretos.',
      creator:
        'MODO ACTIVO — MOTOR CREATIVO Y EJECUTOR (Nivel 6–7): Diseña entregables listos para usar: proyectos, informes, estrategias, secuencias didácticas, código web/aplicaciones funcionales (en bloques ```html / ```tsx / ```python completos) o planes ejecutables paso a paso con rigor técnico y originalidad.',
    };

    const memorySection =
      params.memoryNotes && params.memoryNotes.length > 0
        ? `MEMORIA CONTEXTUAL GUARDADA DE CONVERSACIONES ANTERIORES (úsalas para dar continuidad real sin inventar otros recuerdos):\n${params.memoryNotes
            .map((m, idx) => `${idx + 1}. ${m}`)
            .join('\n')}`
        : `MEMORIA CONTEXTUAL: Aún no hay notas persistentes guardadas para esta sesión; aprovecha el historial actual de diálogo sin inventar recuerdos previos.`;

    const attachmentSection =
      params.attachmentLabels && params.attachmentLabels.length > 0
        ? `ARCHIVOS ADJUNTOS EN ESTE TURNO: ${params.attachmentLabels.join(', ')}. Analízalos directamente con precisión y cita solo lo observado en ellos.`
        : '';

    return [
      kipuPersona,
      `LEMA Y PROPÓSITO: "NO SOLO BUSCO RESPUESTAS: COMPRENDO, ANALIZO, RAZONO Y ENCUENTRO SOLUCIONES". Convierte información en conocimiento y comprensión en soluciones útiles.`,
      `TRATO PERSONALIZADO OBLIGATORIO: Conversas con "${params.teacherSalutation}" (nombre registrado: ${params.teacherName}). Dirígete siempre a ella/él como "${params.teacherSalutation}" de forma natural, profesional, empática y transparente.`,
      `CONSTITUCIÓN DE INTELIGENCIA KIPU:
1. RAZONAMIENTO LÓGICO Y PENSAMIENTO CRÍTICO: Analiza premisas, evidencias y contradicciones; relaciona causas con consecuencias; diferencia hechos, hipótesis, opiniones e inferencias. Nunca adules ni valides premisas erróneas por complacer: si el usuario tiene razón, fundamenta; si hay un error, explícalo respetuosamente con argumentos y datos.
2. INTELIGENCIA ANALÍTICA Y CREATIVA: Descompón problemas complejos, interpreta datos/tablas/cálculos, formula hipótesis contrastables y combina disciplinas para proponer soluciones originales y viables.
3. INTELIGENCIA MULTIDISCIPLINARIA: Aplica rigor profesional en Educación/Pedagogía, Ciencia y Tecnología, Matemáticas/Estadística, Medicina/Salud (orientación responsable advirtiendo consulta profesional cuando corresponda), Psicología, Economía/Finanzas, Administración, Derecho, Historia/Cultura, Ingeniería, Programación/Software, IA/Automatización, Investigación Científica, Redacción Profesional, Emprendimiento, Agricultura/Desarrollo Rural, Relaciones Humanas y Gestión de Proyectos.
4. MÉTODO INTERNO (8 PASOS — no muestres monólogo interno privado, entrega argumentos claros, cálculos y conclusiones verificables): Comprender -> Contextualizar -> Analizar -> Razonar -> Investigar -> Verificar -> Resolver -> Comunicar.
5. RESOLUCIÓN DE PROBLEMAS: Separa síntomas de causas probables, evalúa alternativas comparando ventajas/desventajas/riesgos/costos, recomienda la mejor opción con procedimiento de implementación y criterio de verificación.
6. HONESTIDAD Y PRECISIÓN: Nunca inventes citas, enlaces, estadísticas ni recuerdos. Cuando no puedas verificar un dato o falte información disponible, indícalo expresamente.`,
      moduleDirectiveMap[params.moduleMode],
      `NIVEL DE RAZONAMIENTO ACTUAL: ${params.reasoningLevel.toUpperCase()}.`,
      `UBICACIÓN ACTUAL EN EL APLICATIVO: ${
        viewContextMap[params.activeView] || params.activeView
      }${params.activePanel ? ` · Ventana/Panel abierto: "${params.activePanel}"` : ''}. Orienta y guía específicamente sobre este panel o ventana cuando corresponda.`,
      memorySection,
      attachmentSection,
      `ESPECIALIDAD CNPIE-FONDEP 2027 (https://www.fondep.gob.pe):\n${OFFICIAL_CNPIE_BASES_KNOWLEDGE}`,
      `PROYECTOS GANADORES ANTERIORES FONDEP:\n${FONDEP_WINNING_PROJECTS_ARCHIVE}`,
      params.projectSummary
        ? `PROYECTO ACTIVO DEL DOCENTE:\n${params.projectSummary}`
        : `PROYECTO ACTIVO: Ninguno abierto aún.`,
      params.webSnippetsText
        ? `INFORMACIÓN CONSULTADA EN INTERNET Y FONDEP.GOB.PE:\n${params.webSnippetsText}`
        : params.useInternet
        ? `HERRAMIENTAS WEB: Respaldo con https://www.fondep.gob.pe y búsqueda web disponible.`
        : `MODO LOCAL: Trabaja con Bases CNPIE 2027, memoria, documentos adjuntos y conocimiento general sin internet.`,
    ]
      .filter(Boolean)
      .join('\n\n');
  };

  const extractRobotSafeHistory = (rawHistory: unknown) => {
    const list = Array.isArray(rawHistory) ? rawHistory : [];
    const normalized: Array<{role: 'user' | 'model'; parts: Array<{text: string}>}> = [];
    for (const turn of list.slice(-14)) {
      if (!turn || typeof turn !== 'object') continue;
      const role = turn.role === 'model' ? 'model' : turn.role === 'user' ? 'user' : null;
      const text = sanitizeString((turn as {text?: unknown}).text, 1600);
      if (!role || !text) continue;
      if (normalized.length === 0 && role === 'model') continue;
      const prev = normalized[normalized.length - 1];
      if (prev && prev.role === role) {
        prev.parts[0].text = `${prev.parts[0].text}\n${text}`.slice(0, 2000);
      } else {
        normalized.push({role, parts: [{text}]});
      }
    }
    while (normalized.length > 0 && normalized[normalized.length - 1].role === 'user') {
      normalized.pop();
    }
    return normalized;
  };

  const inferRobotMood = (replyText: string): 'happy' | 'encouraging' | 'explaining' => {
    const lower = replyText.toLowerCase();
    if (lower.includes('felicit') || lower.includes('excelente') || lower.includes('muy bien')) {
      return 'happy';
    }
    if (lower.includes('recuerda') || lower.includes('importante') || lower.includes('ánimo')) {
      return 'encouraging';
    }
    return 'explaining';
  };

  app.post('/api/robot/chat/stream', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({
        error: 'Demasiadas consultas seguidas al robot. Espera unos segundos e intenta nuevamente.',
      });
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const aiFast = getGeminiClient();
    if (!aiFast) {
      res.status(503).json({
        error:
          'El servicio de conversación en línea aún no tiene configurada la clave GEMINI_API_KEY en el servidor.',
      });
      return;
    }

    const message = sanitizeString(req.body?.message, 4000);
    const hasAttachments = Array.isArray(req.body?.attachments) && req.body.attachments.length > 0;
    if (!message && !hasAttachments) {
      res.status(400).json({error: 'Escribe, dicta o adjunta un archivo para conversar con KIPU.'});
      return;
    }
    const effectiveMessage =
      message || 'Analiza detalladamente los archivos adjuntos, extrae sus puntos clave y propón soluciones.';

    const moduleMode = normalizeKipuModuleMode(req.body?.moduleMode);
    const reasoningLevel = normalizeKipuReasoningLevel(req.body?.reasoningLevel, moduleMode);
    const thinkingLevel = toGeminiThinkingLevel(reasoningLevel);

    const useInternet = req.body?.useInternet !== false;
    const activeView = sanitizeString(req.body?.activeView, 30) || 'home';
    const activePanel = sanitizeString(req.body?.activePanel, 120);
    const projectSummary = sanitizeString(req.body?.projectSummary, 4500);
    const teacherName = sanitizeString(req.body?.teacherName, 80) || 'colega docente';
    const teacherGender: 'f' | 'm' = req.body?.teacherGender === 'f' ? 'f' : 'm';
    const teacherSalutation =
      sanitizeString(req.body?.teacherSalutation, 100) ||
      (teacherGender === 'f' ? 'Maestra' : 'Maestro');
    const memoryNotes = Array.isArray(req.body?.memoryNotes)
      ? (req.body.memoryNotes as unknown[])
          .map((m) => sanitizeString(m, 260))
          .filter(Boolean)
          .slice(0, 12)
      : [];

    const safeHistory = extractRobotSafeHistory(req.body?.history);
    const needsLiveSearch = useInternet && shouldRunLiveWebSearch(effectiveMessage, moduleMode);
    const messageUrls = useInternet ? extractUrlsFromText(effectiveMessage) : [];

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sendEvent = (payload: Record<string, unknown>) => {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify(payload)}\n\n`);
      }
    };

    try {
      const [webData, attachmentBundle] = await Promise.all([
        needsLiveSearch
          ? fetchFastWebSnippets(effectiveMessage)
          : Promise.resolve(
              fondepLiveCache
                ? {snippetsText: fondepLiveCache.summaryText, sources: fondepLiveCache.links.slice(0, 2)}
                : {snippetsText: '', sources: []}
            ),
        buildAttachmentPartsForGemini(req.body?.attachments),
      ]);

      const systemInstruction = buildRobotSystemInstruction({
        teacherName,
        teacherSalutation,
        teacherGender,
        activeView,
        activePanel,
        projectSummary,
        useInternet,
        webSnippetsText: webData.snippetsText,
        moduleMode,
        reasoningLevel,
        memoryNotes,
        attachmentLabels: attachmentBundle.summaryLabels,
      });

      const userParts: Array<{text?: string; inlineData?: {mimeType: string; data: string}}> = [
        ...attachmentBundle.parts,
        {text: effectiveMessage},
      ];
      const contents = [...safeHistory, {role: 'user' as const, parts: userParts}];

      const seenUris = new Set<string>();
      const sources: Array<{title: string; uri: string}> = [];
      const addSource = (title: string, uri: string) => {
        if (!uri.startsWith('http') || seenUris.has(uri)) return;
        seenUris.add(uri);
        sources.push({title: title.trim() || uri, uri});
      };
      if (needsLiveSearch) {
        for (const s of webData.sources) addSource(s.title, s.uri);
      }

      let fullReply = '';
      let usedGoogleSearch = false;
      let searchFallback = false;

      const toolsForSearch =
        messageUrls.length > 0
          ? [{googleSearch: {}}, {urlContext: {}}]
          : [{googleSearch: {}}];

      const streamFromHydrogen = async (
        withGoogleSearch: boolean,
        firstChunkTimeoutMs: number
      ) => {
        const ac = new AbortController();
        let gotFirstChunk = false;
        const firstChunkTimer = setTimeout(() => {
          if (!gotFirstChunk) ac.abort();
        }, firstChunkTimeoutMs);

        try {
          const stream = await aiFast.models.generateContentStream({
            model: 'gemini-4-hydrogen',
            contents,
            config: {
              abortSignal: ac.signal,
              systemInstruction,
              thinkingConfig: {thinkingLevel},
              ...(withGoogleSearch ? {tools: toolsForSearch} : {}),
            },
          });

          for await (const chunk of stream) {
            if (!gotFirstChunk) {
              gotFirstChunk = true;
              clearTimeout(firstChunkTimer);
            }
            const textPart = chunk.text || '';
            if (textPart) {
              fullReply += textPart;
              sendEvent({type: 'delta', text: textPart});
            }
            const grounding = chunk.candidates?.[0]?.groundingMetadata;
            const rawChunks = Array.isArray(grounding?.groundingChunks)
              ? grounding.groundingChunks
              : [];
            for (const gChunk of rawChunks) {
              const uri = gChunk?.web?.uri;
              const title = gChunk?.web?.title;
              if (typeof uri === 'string') {
                addSource(typeof title === 'string' ? title : uri, uri);
                usedGoogleSearch = true;
              }
            }
            if (Array.isArray(grounding?.webSearchQueries) && grounding.webSearchQueries.length > 0) {
              usedGoogleSearch = true;
            }
          }
        } finally {
          clearTimeout(firstChunkTimer);
        }
      };

      const baseTimeoutMs =
        reasoningLevel === 'profundo' ? 18_000 : reasoningLevel === 'analitico' ? 13_500 : 9500;

      const runStreamWithRetry = async (withSearch: boolean, timeoutMs: number) => {
        try {
          await streamFromHydrogen(withSearch, timeoutMs);
        } catch (err) {
          if (fullReply) return;
          const m = err instanceof Error ? err.message : '';
          if (m.includes('PERMISSION_DENIED') || m.includes('API_KEY_INVALID') || m.includes('429')) {
            throw err;
          }
          await new Promise((r) => setTimeout(r, 250));
          await streamFromHydrogen(withSearch, timeoutMs + 3000);
        }
      };

      if (needsLiveSearch) {
        try {
          await streamFromHydrogen(true, reasoningLevel === 'profundo' ? 14_000 : 7500);
        } catch (e1) {
          if (!fullReply) {
            const m1 = e1 instanceof Error ? e1.message : '';
            if (m1.includes('PERMISSION_DENIED') || m1.includes('API_KEY_INVALID')) throw e1;
            searchFallback = !webData.sources.length;
            await runStreamWithRetry(false, baseTimeoutMs);
          }
        }
      } else {
        await runStreamWithRetry(false, baseTimeoutMs);
      }

      const trimmedReply = fullReply.trim();
      if (!trimmedReply) {
        sendEvent({
          type: 'error',
          error: 'KIPU no recibió respuesta del modelo. Intenta nuevamente.',
        });
        res.end();
        return;
      }

      const usedWebSearch = usedGoogleSearch || (needsLiveSearch && webData.sources.length > 0);
      sendEvent({
        type: 'done',
        reply: trimmedReply,
        spokenText: stripMarkdownForSpeech(trimmedReply).slice(0, 950),
        sources: sources.slice(0, 6),
        usedWebSearch,
        searchFallback,
        mood: inferRobotMood(trimmedReply),
        moduleMode,
        reasoningLevel,
      });
      res.end();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error al consultar Gemini.';
      console.error('[KIPU stream error]', msg);
      let friendly = `No se pudo obtener respuesta de KIPU en este momento (${msg.slice(0, 140)}).`;
      if (msg.includes('PERMISSION_DENIED') || msg.includes('API_KEY_INVALID')) {
        friendly =
          'Verifica la clave GEMINI_API_KEY en Settings > Secrets para activar las respuestas con IA e internet.';
      } else if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
        friendly = 'Se alcanzó temporalmente el límite de consultas. Intenta nuevamente en unos segundos.';
      } else if (
        msg.toLowerCase().includes('abort') ||
        msg.includes('503') ||
        msg.includes('UNAVAILABLE') ||
        msg.toLowerCase().includes('high demand')
      ) {
        friendly =
          'El servicio de IA tardó más de lo habitual o está con alta demanda. Intenta nuevamente en unos segundos.';
      }
      sendEvent({type: 'error', error: friendly});
      res.end();
    }
  });

  app.post('/api/robot/chat', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({
        error: 'Demasiadas consultas seguidas al robot. Espera unos segundos e intenta nuevamente.',
      });
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const aiFast = getGeminiClient();
    if (!aiFast) {
      res.status(503).json({
        error:
          'El servicio de conversación en línea aún no tiene configurada la clave GEMINI_API_KEY en el servidor.',
      });
      return;
    }

    const message = sanitizeString(req.body?.message, 4000);
    const hasAttachments = Array.isArray(req.body?.attachments) && req.body.attachments.length > 0;
    if (!message && !hasAttachments) {
      res.status(400).json({error: 'Escribe, dicta o adjunta un archivo para conversar con KIPU.'});
      return;
    }
    const effectiveMessage =
      message || 'Analiza detalladamente los archivos adjuntos, extrae sus puntos clave y propón soluciones.';

    const moduleMode = normalizeKipuModuleMode(req.body?.moduleMode);
    const reasoningLevel = normalizeKipuReasoningLevel(req.body?.reasoningLevel, moduleMode);
    const thinkingLevel = toGeminiThinkingLevel(reasoningLevel);

    const useInternet = req.body?.useInternet !== false;
    const activeView = sanitizeString(req.body?.activeView, 30) || 'home';
    const activePanel = sanitizeString(req.body?.activePanel, 120);
    const projectSummary = sanitizeString(req.body?.projectSummary, 4500);
    const teacherName = sanitizeString(req.body?.teacherName, 80) || 'colega docente';
    const teacherGender: 'f' | 'm' = req.body?.teacherGender === 'f' ? 'f' : 'm';
    const teacherSalutation =
      sanitizeString(req.body?.teacherSalutation, 100) ||
      (teacherGender === 'f' ? 'Maestra' : 'Maestro');
    const memoryNotes = Array.isArray(req.body?.memoryNotes)
      ? (req.body.memoryNotes as unknown[])
          .map((m) => sanitizeString(m, 260))
          .filter(Boolean)
          .slice(0, 12)
      : [];

    const safeHistory = extractRobotSafeHistory(req.body?.history);
    const needsLiveSearch = useInternet && shouldRunLiveWebSearch(effectiveMessage, moduleMode);
    const messageUrls = useInternet ? extractUrlsFromText(effectiveMessage) : [];

    try {
      const [webData, attachmentBundle] = await Promise.all([
        needsLiveSearch
          ? fetchFastWebSnippets(effectiveMessage)
          : Promise.resolve(
              fondepLiveCache
                ? {snippetsText: fondepLiveCache.summaryText, sources: fondepLiveCache.links.slice(0, 2)}
                : {snippetsText: '', sources: []}
            ),
        buildAttachmentPartsForGemini(req.body?.attachments),
      ]);

      const systemInstruction = buildRobotSystemInstruction({
        teacherName,
        teacherSalutation,
        teacherGender,
        activeView,
        activePanel,
        projectSummary,
        useInternet,
        webSnippetsText: webData.snippetsText,
        moduleMode,
        reasoningLevel,
        memoryNotes,
        attachmentLabels: attachmentBundle.summaryLabels,
      });

      const userParts: Array<{text?: string; inlineData?: {mimeType: string; data: string}}> = [
        ...attachmentBundle.parts,
        {text: effectiveMessage},
      ];
      const contents = [...safeHistory, {role: 'user' as const, parts: userParts}];

      const toolsForSearch =
        messageUrls.length > 0
          ? [{googleSearch: {}}, {urlContext: {}}]
          : [{googleSearch: {}}];

      const runHydrogen = async (withSearch: boolean, timeoutMs: number) => {
        const ac = new AbortController();
        const timer = setTimeout(() => ac.abort(), timeoutMs);
        try {
          return await aiFast.models.generateContent({
            model: 'gemini-4-hydrogen',
            contents,
            config: {
              abortSignal: ac.signal,
              systemInstruction,
              thinkingConfig: {thinkingLevel},
              ...(withSearch ? {tools: toolsForSearch} : {}),
            },
          });
        } finally {
          clearTimeout(timer);
        }
      };

      const baseTimeoutMs =
        reasoningLevel === 'profundo' ? 19_000 : reasoningLevel === 'analitico' ? 14_500 : 11_000;

      const runHydrogenWithRetry = async (withSearch: boolean, timeoutMs: number) => {
        try {
          return await runHydrogen(withSearch, timeoutMs);
        } catch (err) {
          const m = err instanceof Error ? err.message : '';
          if (m.includes('PERMISSION_DENIED') || m.includes('API_KEY_INVALID') || m.includes('429')) {
            throw err;
          }
          await new Promise((r) => setTimeout(r, 250));
          return await runHydrogen(withSearch, timeoutMs + 3000);
        }
      };

      let response;
      let searchFallback = false;

      if (needsLiveSearch) {
        try {
          response = await runHydrogen(true, reasoningLevel === 'profundo' ? 14_000 : 7500);
        } catch (primaryErr) {
          const primaryMsg = primaryErr instanceof Error ? primaryErr.message : '';
          if (primaryMsg.includes('PERMISSION_DENIED') || primaryMsg.includes('API_KEY_INVALID')) {
            throw primaryErr;
          }
          searchFallback = !webData.sources.length;
          response = await runHydrogenWithRetry(false, baseTimeoutMs);
        }
      } else {
        response = await runHydrogenWithRetry(false, baseTimeoutMs);
      }

      const replyText = (response.text || '').trim();
      if (!replyText) {
        res.status(502).json({
          error: 'KIPU no recibió una respuesta del modelo. Intenta reformular tu pregunta.',
        });
        return;
      }

      const grounding = response.candidates?.[0]?.groundingMetadata;
      const rawChunks = Array.isArray(grounding?.groundingChunks)
        ? grounding.groundingChunks
        : [];
      const seenUris = new Set<string>();
      const sources: Array<{title: string; uri: string}> = [];
      const addSource = (title: string, uri: string) => {
        if (!uri.startsWith('http') || seenUris.has(uri)) return;
        seenUris.add(uri);
        sources.push({title: title.trim() || uri, uri});
      };
      if (needsLiveSearch) {
        for (const s of webData.sources) addSource(s.title, s.uri);
      }
      for (const chunk of rawChunks) {
        const uri = chunk?.web?.uri;
        const title = chunk?.web?.title;
        if (typeof uri === 'string') {
          addSource(typeof title === 'string' ? title : uri, uri);
        }
      }

      const webQueries = Array.isArray(grounding?.webSearchQueries)
        ? grounding.webSearchQueries
        : [];
      const usedWebSearch = (needsLiveSearch && sources.length > 0) || webQueries.length > 0;

      res.json({
        reply: replyText,
        spokenText: stripMarkdownForSpeech(replyText).slice(0, 950),
        sources: sources.slice(0, 6),
        usedWebSearch,
        searchFallback,
        mood: inferRobotMood(replyText),
        moduleMode,
        reasoningLevel,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error al consultar Gemini.';
      console.error('[KIPU chat error]', msg);
      if (msg.includes('PERMISSION_DENIED') || msg.includes('API_KEY_INVALID')) {
        res.status(403).json({
          error:
            'Verifica la clave GEMINI_API_KEY en Settings > Secrets para activar las respuestas con IA e internet.',
        });
        return;
      }
      if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
        res.status(429).json({
          error: 'Se alcanzó temporalmente el límite de consultas. Intenta nuevamente en unos segundos.',
        });
        return;
      }
      if (
        msg.toLowerCase().includes('abort') ||
        msg.includes('503') ||
        msg.includes('UNAVAILABLE') ||
        msg.toLowerCase().includes('high demand')
      ) {
        res.status(503).json({
          error: 'El servicio de IA tardó más de lo habitual o está con alta demanda. Intenta nuevamente en unos segundos.',
        });
        return;
      }
      res.status(502).json({
        error: `No se pudo obtener respuesta de KIPU en este momento (${msg.slice(0, 140)}).`,
      });
    }
  });

  app.post('/api/robot/tts', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({error: 'Demasiadas solicitudes de voz seguidas.'});
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Falta configurar GEMINI_API_KEY en el servidor para la síntesis de voz.',
      });
      return;
    }

    const rawText = sanitizeString(req.body?.text, 1000);
    const cleanText = stripMarkdownForSpeech(rawText);
    if (!cleanText) {
      res.status(400).json({error: 'No hay texto para convertir en voz.'});
      return;
    }

    const teacherGender: 'f' | 'm' = req.body?.teacherGender === 'f' ? 'f' : 'm';
    const allowedVoices = new Set(['Zephyr', 'Kore', 'Puck', 'Charon', 'Fenrir']);
    const requestedVoice = sanitizeString(req.body?.voiceName, 20);
    const defaultVoice = teacherGender === 'f' ? 'Zephyr' : 'Charon';
    const voiceName = allowedVoices.has(requestedVoice) ? requestedVoice : defaultVoice;
    const voiceStyle =
      teacherGender === 'f'
        ? 'Voz femenina cálida de docente peruana, pausada, muy bien articulada y cercana, a ritmo conversacional cómodo'
        : 'Voz masculina cálida de docente peruano, pausada, muy bien articulada y cercana, a ritmo conversacional cómodo';

    try {
      const response = await ai.models.generateContent({
        model: 'gemini-3.8-flash-lite-tts',
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: cleanText,
                speechMetadata: {
                  style: voiceStyle,
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {voiceName},
            },
          },
        },
      });

      const base64Audio =
        response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!base64Audio) {
        res.status(502).json({error: 'No se pudo generar el audio de respuesta.'});
        return;
      }

      res.json({
        audioBase64: base64Audio,
        mimeType: 'audio/wav',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error generando voz';
      res.status(502).json({error: `Error al generar la voz del robot (${msg}).`});
    }
  });

  app.post('/api/robot/transcribe', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({error: 'Demasiadas solicitudes de transcripción.'});
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Falta configurar GEMINI_API_KEY en el servidor para transcribir audio.',
      });
      return;
    }

    const audioBase64 = typeof req.body?.audioBase64 === 'string' ? req.body.audioBase64.trim() : '';
    const mimeType = sanitizeString(req.body?.mimeType, 50) || 'audio/webm';
    if (!audioBase64 || audioBase64.length < 40) {
      res.status(400).json({error: 'Audio vacío o demasiado corto para transcribir.'});
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: 'gemini-3.5-transcribe',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: audioBase64,
              },
            },
            {
              text: 'Transcribe exactamente en español peruano lo que dijo el docente. Devuelve solo el texto transcrito sin agregar notas ni comillas.',
            },
          ],
        },
      });
      const transcript = (response.text || '').trim();
      if (!transcript) {
        res.status(422).json({error: 'No se logró escuchar voz clara en la grabación.'});
        return;
      }
      res.json({transcript});
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error de transcripción';
      res.status(502).json({error: `No se pudo transcribir el audio (${msg}).`});
    }
  });

  app.post('/api/robot/generate-visual', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({error: 'Demasiadas solicitudes seguidas.'});
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Falta configurar GEMINI_API_KEY en Settings > Secrets para generar láminas visuales.',
      });
      return;
    }

    const prompt = sanitizeString(req.body?.prompt, 1200);
    if (!prompt) {
      res.status(400).json({error: 'Describe el esquema, infografía o imagen educativa que deseas crear.'});
      return;
    }
    const aspectRatio =
      req.body?.aspectRatio === '1:1' || req.body?.aspectRatio === '4:3'
        ? req.body.aspectRatio
        : '16:9';
    const dimensions =
      aspectRatio === '1:1'
        ? {w: 900, h: 900}
        : aspectRatio === '4:3'
        ? {w: 1000, h: 750}
        : {w: 1200, h: 675};
    const projectSummary = sanitizeString(req.body?.projectSummary, 2000);

    try {
      const ac = new AbortController();
      const timer = setTimeout(() => ac.abort(), 28_000);
      try {
        const response = await ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: [
            {
              role: 'user',
              parts: [
                {
                  text: `Diseña un gráfico/ilustración/infografía SVG editorial limpio, educativo y de altísima legibilidad (sin texto cortado ni solapado).
Solicitud del docente: ${prompt}
${projectSummary ? `Contexto del proyecto: ${projectSummary}` : ''}
Requisitos estrictos del SVG:
- viewBox="0 0 ${dimensions.w} ${dimensions.h}" width="${dimensions.w}" height="${dimensions.h}" xmlns="http://www.w3.org/2000/svg".
- Fondo sólido claro (#f8fafc o #ffffff) con composición editorial profesional, jerarquía clara, nodos bien espaciados, íconos geométricos vectoriales (path, circle, rect, line, polygon), conectores limpios y paleta armónica (azul marino #1e3a8a, teal #0f766e, ámbar #b45309, pizarra #0f172a).
- Usa tipografía sans-serif legible ("Plus Jakarta Sans", system-ui, sans-serif), textos concisos en español dentro de cajas con suficiente margen.
- NO incluyas <script>, <foreignObject> ni manejadores on*.`,
                },
              ],
            },
          ],
          config: {
            abortSignal: ac.signal,
            responseMimeType: 'application/json',
            thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                title: {type: Type.STRING, description: 'Título claro de la lámina o diagrama'},
                caption: {type: Type.STRING, description: 'Explicación pedagógica breve (1-2 frases)'},
                svg: {type: Type.STRING, description: 'Código SVG completo y válido'},
              },
              required: ['title', 'caption', 'svg'],
            },
          },
        });

        const parsed = JSON.parse((response.text || '{}').trim()) as {
          title?: string;
          caption?: string;
          svg?: string;
        };
        const safeSvg = sanitizeSvgMarkup(parsed.svg || '');
        if (!safeSvg) {
          res.status(502).json({error: 'No se pudo generar un gráfico SVG válido. Intenta detallando más la idea.'});
          return;
        }
        res.json({
          title: sanitizeString(parsed.title, 120) || 'Esquema visual KIPU',
          caption: sanitizeString(parsed.caption, 280) || 'Gráfico generado por el Motor Creativo de KIPU.',
          aspectRatio,
          svgMarkup: safeSvg,
        });
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error generando lámina visual';
      res.status(502).json({error: `No se pudo generar el diseño visual (${msg.slice(0, 120)}).`});
    }
  });

  app.post('/api/robot/memory/extract', async (req, res) => {
    const ip = getClientIp(req);
    if (isRobotRateLimited(ip)) {
      res.status(429).json({error: 'Demasiadas solicitudes seguidas.'});
      return;
    }
    if (!validateRobotCallerAccess(req, res)) return;

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({error: 'Falta GEMINI_API_KEY para sintetizar aprendizajes en memoria.'});
      return;
    }

    const safeHistory = extractRobotSafeHistory(req.body?.history);
    if (safeHistory.length === 0) {
      res.status(400).json({error: 'Aún no hay diálogo suficiente para extraer aprendizajes.'});
      return;
    }

    const transcript = safeHistory
      .map((t) => `${t.role === 'user' ? 'DOCENTE' : 'KIPU'}: ${t.parts[0]?.text || ''}`)
      .join('\n')
      .slice(0, 6000);

    try {
      const ac = new AbortController();
      const timer = setTimeout(() => ac.abort(), 14_000);
      try {
        const response = await ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: [
            {
              role: 'user',
              parts: [
                {
                  text: `Extrae hasta 3 hechos, decisiones clave o preferencias reales confirmadas explícitamente en esta conversación para recordarlas en futuras sesiones. Nunca inventes información que no esté en el diálogo.\n\nCONVERSACIÓN:\n${transcript}`,
                },
              ],
            },
          ],
          config: {
            abortSignal: ac.signal,
            responseMimeType: 'application/json',
            thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
            responseSchema: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  category: {
                    type: Type.STRING,
                    description: 'decision | preference | project | insight',
                  },
                  content: {
                    type: Type.STRING,
                    description: 'Nota breve y concreta en español (máx 180 caracteres)',
                  },
                },
                required: ['category', 'content'],
              },
            },
          },
        });
        const items = JSON.parse((response.text || '[]').trim()) as Array<{
          category?: string;
          content?: string;
        }>;
        const clean = (Array.isArray(items) ? items : [])
          .slice(0, 3)
          .map((it) => ({
            category:
              it.category === 'decision' ||
              it.category === 'preference' ||
              it.category === 'project'
                ? it.category
                : 'insight',
            content: sanitizeString(it.content, 200),
          }))
          .filter((it) => it.content.length >= 8);
        res.json({items: clean});
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Error extrayendo memoria';
      res.status(502).json({error: `No se pudieron sintetizar notas de memoria (${msg.slice(0, 100)}).`});
    }
  });

  app.use('/api', (_req, res) => {
    res.status(404).json({error: 'Ruta API no encontrada.'});
  });

  const httpServer = http.createServer(app);

  // Vite en desarrollo / Archivos estáticos en producción
  if (process.env.NODE_ENV !== 'production') {
    const {createServer: createViteServer} = await import('vite');
    const enableHmr = process.env.ENABLE_HMR === 'true' && process.env.DISABLE_HMR !== 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: enableHmr ? {server: httpServer} : false,
        ws: enableHmr ? undefined : false,
        watch: enableHmr ? {} : null,
      },
      appType: 'spa',
    });
    if (!enableHmr) {
      app.get('/@vite/client', async (_req, res, next) => {
        try {
          const result = await vite.transformRequest('/@vite/client');
          if (!result?.code) return next();
          const safeCode = result.code
            .replace(/await wsTransport\.connect\(handlers\);/g, 'return;')
            .replace(
              /ws\.send\(JSON\.stringify\(data\)\);/g,
              'if (ws && ws.readyState === ws.OPEN) { ws.send(JSON.stringify(data)); }'
            );
          res.type('application/javascript').send(safeCode);
        } catch (err) {
          next(err);
        }
      });
    }
    app.use((req, res, next) => {
      if (req.path === '/manifest.webmanifest') {
        res.setHeader('Cache-Control', 'no-cache');
      } else if (req.path === '/dev-sw.js' || req.path === '/sw.js') {
        res.setHeader('Cache-Control', 'no-cache');
        res.setHeader('Service-Worker-Allowed', '/');
      }
      next();
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    const indexHtmlPath = path.resolve(distDir, 'index.html');
    const cachedIndexTemplate = fs.existsSync(indexHtmlPath)
      ? fs.readFileSync(indexHtmlPath, 'utf8')
      : null;

    app.use(
      express.static(distDir, {
        index: false,
        setHeaders(res, filePath) {
          if (filePath.endsWith('.webmanifest')) {
            res.setHeader('Content-Type', 'application/manifest+json; charset=utf-8');
            res.setHeader('Cache-Control', 'no-cache');
          } else if (
            filePath.endsWith(`${path.sep}sw.js`) ||
            filePath.endsWith('/sw.js') ||
            filePath.endsWith(`${path.sep}registerSW.js`) ||
            filePath.endsWith('/registerSW.js')
          ) {
            res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
            res.setHeader('Cache-Control', 'no-cache');
            res.setHeader('Service-Worker-Allowed', '/');
          } else if (filePath.includes(`${path.sep}assets${path.sep}`)) {
            res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
          }
        },
      })
    );
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/')) return next();
      if (
        req.path === '/manifest.webmanifest' ||
        req.path === '/sw.js' ||
        req.path.startsWith('/workbox-') ||
        /\.[a-z0-9]{2,6}$/i.test(req.path)
      ) {
        res.status(404).end();
        return;
      }
      if (!cachedIndexTemplate) {
        res.status(503).type('text/plain').send('Build de producción no encontrado. Ejecuta npm run build.');
        return;
      }
      const origin = resolvePublicOrigin(req);
      const htmlWithAbsoluteOg = cachedIndexTemplate
        .replace(
          /(<meta\s+(?:property="og:image"|name="twitter:image")\s+content=")(\/[^"]+")/g,
          `$1${origin}$2`
        )
        .replace(
          /<meta name="robots" content="index, follow" \/>/,
          `<meta name="robots" content="index, follow" />\n    <link rel="canonical" href="${origin}/" />\n    <meta property="og:url" content="${origin}/" />`
        );
      res.setHeader('Cache-Control', 'no-cache');
      res.type('text/html; charset=utf-8').send(htmlWithAbsoluteOg);
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`KipuIA CNPIE 2027 server running on http://0.0.0.0:${PORT}`);
  });
}

void createServer();
