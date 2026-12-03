import { useCallback, useEffect, useState } from "react";
import { getDocumentGroups } from "../services/documents";
import type { DocumentGroup } from "../types/document";

export function useDocumentGroups() {
  const [documentGroups, setDocumentGroups] = useState<DocumentGroup[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const groups = await getDocumentGroups();
      setDocumentGroups(groups);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return { documentGroups, loading, error, refresh };
}