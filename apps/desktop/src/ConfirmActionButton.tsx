import { useEffect, useRef, useState } from "react";
import { useI18n } from "./i18n";

/** Consent belongs to one visible target and is consumed before invoking the action. */
export function ConfirmActionButton({ identity, label, description, disabled, className, onConfirm }: {
  identity: string;
  label: string;
  description: string;
  disabled?: boolean;
  className?: string;
  onConfirm: () => void;
}) {
  const { t, language } = useI18n();
  const [pending, setPending] = useState<string | null>(null);
  const pendingRef = useRef<string | null>(null);
  useEffect(() => {
    pendingRef.current = null;
    setPending(null);
  }, [identity, language]);

  return <div>
    <button type="button" className={className} disabled={disabled} onClick={() => {
      pendingRef.current = identity;
      setPending(identity);
    }}>{label}</button>
    {pending === identity && <div role="alertdialog" aria-label={label}>
      <p>{description}</p>
      <button type="button" className="danger-button" disabled={disabled} onClick={() => {
        if (disabled || pendingRef.current !== identity) return;
        pendingRef.current = null;
        setPending(null);
        onConfirm();
      }}>{t("review.confirm")}</button>
      <button type="button" className="secondary-action" onClick={() => {
        pendingRef.current = null;
        setPending(null);
      }}>{t("review.cancel")}</button>
    </div>}
  </div>;
}
