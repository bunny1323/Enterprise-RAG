interface ConfidenceBadgeProps {
  score?: number;
  label?: string;
  percentage?: number | null;
}

function resolveDisplay(
  score?: number,
  label?: string,
  percentage?: number | null
): { text: string; className: string; pct: number | null } {
  const upperLabel = (label || "").toUpperCase();

  let validPct: number | null = null;
  if (typeof percentage === "number" && Number.isFinite(percentage)) {
    validPct = Math.max(0, Math.min(100, Math.round(percentage)));
  } else if (typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1) {
    validPct = Math.round(score * 100);
  }

  if (upperLabel === "NOT_ASSESSED" || validPct === null) {
    return {
      text: "Confidence: Not assessed",
      className: "text-ink-soft bg-surface-sunk",
      pct: null,
    };
  }

  if (upperLabel === "HIGH" || (!upperLabel && validPct >= 70)) {
    return { text: "High confidence", className: "text-good bg-good-soft", pct: validPct };
  }
  if (upperLabel === "MEDIUM" || (!upperLabel && validPct >= 45)) {
    return { text: "Medium confidence", className: "text-amber bg-amber-soft", pct: validPct };
  }
  return { text: "Low confidence", className: "text-bad bg-bad-soft", pct: validPct };
}

export function ConfidenceBadge({ score, label, percentage }: ConfidenceBadgeProps) {
  if (
    score === undefined &&
    label === undefined &&
    (percentage === undefined || percentage === null)
  ) {
    return null;
  }

  const { text, className, pct } = resolveDisplay(score, label, percentage);
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium font-mono ${className}`}
    >
      {pct !== null ? `${text} (${pct}%)` : text}
    </span>
  );
}
