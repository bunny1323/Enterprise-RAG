import { ShieldCheck, ShieldAlert } from "lucide-react";

interface GroundingBadgeProps {
  hallucinationStatus?: boolean;
  verificationStatus?: string;
}

export function GroundingBadge({
  hallucinationStatus,
  verificationStatus,
}: GroundingBadgeProps) {
  const status = (verificationStatus || "").toUpperCase();

  if (!status && (hallucinationStatus === undefined || hallucinationStatus === null)) {
    return null;
  }

  if (status === "UNSUPPORTED" || (!status && hallucinationStatus)) {
    return (
      <div className="flex items-start gap-2 rounded-md bg-bad-soft px-3 py-2 text-sm text-bad">
        <ShieldAlert className="h-4 w-4 mt-0.5 shrink-0" />
        <div>
          <p className="font-medium">Insufficient evidence</p>
          <p className="text-xs mt-0.5 text-ink-soft">
            The retrieved documents do not adequately support these claims.
          </p>
        </div>
      </div>
    );
  }

  if (status === "PARTIALLY_SUPPORTED") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-soft px-2.5 py-1 text-xs font-medium text-amber">
        <ShieldAlert className="h-3 w-3" />
        Partially grounded response
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-good-soft px-2.5 py-1 text-xs font-medium text-good">
      <ShieldCheck className="h-3 w-3" />
      Grounded response
    </span>
  );
}
