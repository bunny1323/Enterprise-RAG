import { api, toApiError } from "./api";
import type {
  DocumentRecord,
  DocumentStatus,
  UploadResponse,
  DocumentGroup,
  DocumentGroupDetail,
} from "../types/document";

/**
 * Endpoint note: the handoff docs disagree on whether this is
 * POST /api/v1/documents or POST /api/v1/documents/upload. The detailed
 * spec (and the running backend's /docs) is the source of truth — this
 * uses /api/v1/documents. Update here if the live schema differs.
 */
const DOCUMENTS_PATH = "/api/v1/documents";
const DOCUMENT_GROUPS_PATH = "/api/v1/documents/groups";

export async function uploadDocument(
  file: File,
  industry: string,
  title?: string,
  documentType?: string
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("industry", industry || "manufacturing");
  if (title) formData.append("title", title);
  if (documentType) formData.append("document_type", documentType);

  try {
    const res = await api.post<UploadResponse>(DOCUMENTS_PATH, formData, {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    });
    return res.data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function getDocumentStatus(
  documentId: string
): Promise<DocumentStatus> {
  try {
    const res = await api.get<any>(
      `${DOCUMENTS_PATH}/${documentId}/status`
    );
    const data = res.data;
    return {
      document_id: String(data.document_id || documentId),
      status: data.status,
      progress_percent: data.progress_percent,
      indexed_chunks: data.indexed_chunks,
      indexed_images: data.indexed_images,
      elapsed_seconds: data.elapsed_seconds,
      error: data.error || data.error_message,
    };
  } catch (err) {
    throw toApiError(err);
  }
}

export async function getDocuments(): Promise<DocumentRecord[]> {
  try {
    const res = await api.get<any>(DOCUMENTS_PATH);
    const rawList = Array.isArray(res.data)
      ? res.data
      : Array.isArray(res.data?.documents)
      ? res.data.documents
      : [];

    return rawList.map((doc: any) => ({
      document_id: String(doc.document_id || doc.id),
      title: doc.title || doc.file_name || doc.document_id,
      file_name: doc.file_name,
      industry: doc.industry,
      document_type: doc.document_type,
      status: doc.status || "PENDING",
      created_at: doc.created_at,
      indexed_chunks: doc.indexed_chunks,
      indexed_images: doc.indexed_images,
    }));
  } catch (err) {
    throw toApiError(err);
  }
}

// ── Document Group API ────────────────────────────────────────────────────

export async function getDocumentGroups(): Promise<DocumentGroup[]> {
  try {
    const res = await api.get<any>(DOCUMENT_GROUPS_PATH);
    const rawList = Array.isArray(res.data)
      ? res.data
      : Array.isArray(res.data?.groups)
      ? res.data.groups
      : [];

    return rawList.map((g: any) => ({
      group_id: String(g.group_id || g.id),
      name: g.name,
      description: g.description,
      industry: g.industry,
      document_count: g.document_count,
      created_at: g.created_at,
      updated_at: g.updated_at,
    }));
  } catch (err) {
    throw toApiError(err);
  }
}

export async function getDocumentGroup(groupId: string): Promise<DocumentGroupDetail> {
  try {
    const res = await api.get<any>(`${DOCUMENT_GROUPS_PATH}/${groupId}`);
    const data = res.data;
    return {
      group_id: String(data.group_id),
      name: data.name,
      description: data.description,
      industry: data.industry,
      document_count: data.document_count,
      created_at: data.created_at,
      updated_at: data.updated_at,
      documents: (data.documents || []).map((doc: any) => ({
        document_id: String(doc.document_id || doc.id),
        title: doc.title || doc.file_name || doc.document_id,
        file_name: doc.file_name,
        industry: doc.industry,
        document_type: doc.document_type,
        status: doc.status || "PENDING",
        created_at: doc.created_at,
        indexed_chunks: doc.indexed_chunks,
        indexed_images: doc.indexed_images,
      })),
    };
  } catch (err) {
    throw toApiError(err);
  }
}

export async function createDocumentGroup(
  name: string,
  description?: string,
  industry?: string
): Promise<DocumentGroup> {
  try {
    const res = await api.post<DocumentGroup>(DOCUMENT_GROUPS_PATH, {
      name,
      description,
      industry,
    });
    return res.data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function updateDocumentGroup(
  groupId: string,
  name?: string,
  description?: string
): Promise<DocumentGroup> {
  try {
    const res = await api.patch<DocumentGroup>(`${DOCUMENT_GROUPS_PATH}/${groupId}`, {
      name,
      description,
    });
    return res.data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function deleteDocumentGroup(groupId: string, force: boolean = false): Promise<void> {
  try {
    await api.delete(`${DOCUMENT_GROUPS_PATH}/${groupId}`, {
      params: { force },
    });
  } catch (err) {
    throw toApiError(err);
  }
}

export async function assignDocumentsToGroup(
  groupId: string,
  documentIds: string[]
): Promise<void> {
  try {
    await api.post(`${DOCUMENT_GROUPS_PATH}/${groupId}/documents`, {
      document_ids: documentIds,
    });
  } catch (err) {
    throw toApiError(err);
  }
}

export async function removeDocumentFromGroup(
  groupId: string,
  documentId: string
): Promise<void> {
  try {
    await api.delete(`${DOCUMENT_GROUPS_PATH}/${groupId}/documents/${documentId}`);
  } catch (err) {
    throw toApiError(err);
  }
}

export async function deleteDocument(documentId: string): Promise<{ status: string; document_id: string }> {
  try {
    const res = await api.delete<{ status: string; document_id: string }>(
      `${DOCUMENTS_PATH}/${documentId}`
    );
    return res.data;
  } catch (err) {
    throw toApiError(err);
  }
}
