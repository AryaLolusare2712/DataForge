import { useId, useLayoutEffect, useRef, useState } from "react";
import { useI18n } from "./i18n";

/** Consent belongs to one visible target and is consumed before invoking the action. */
export function ConfirmActionButton({ identity, label, description, disabled, className, onRequest, onConfirm }: {
  identity: string;
  label: string;
  description: string;
  disabled?: boolean;
  className?: string;
  onRequest?: () => boolean;
  onConfirm: () => void;
}) {
  const { t, language } = useI18n();
  const [pending, setPending] = useState<string | null>(null);
  const pendingRef = useRef<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  const descriptionId = useId();
  useLayoutEffect(() => {
    pendingRef.current = null;
    setPending(null);
  }, [identity, language, disabled]);
  useLayoutEffect(() => {
    if (pending !== null && pending === pendingRef.current) cancelRef.current?.focus();
  }, [pending]);

  function close() {
    pendingRef.current = null;
    setPending(null);
    triggerRef.current?.focus();
  }

  return <div>
    <button ref={triggerRef} type="button" className={className} disabled={disabled} onClick={() => {
      if (onRequest && !onRequest()) return;
      pendingRef.current = identity;
      setPending(identity);
      cancelRef.current?.focus();
    }}>{label}</button>
    {pending === identity && <div className="confirm-panel" role="alertdialog" aria-label={label}
      aria-describedby={descriptionId} onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.stopPropagation();
          close();
        }
      }}>
      <p id={descriptionId}>{description}</p>
      <button type="button" className="secondary-action danger-button" disabled={disabled} onClick={() => {
        if (disabled || pendingRef.current !== identity) return;
        close();
        onConfirm();
      }}>{t("review.confirm")}</button>
      <button ref={cancelRef} type="button" className="secondary-action" onClick={close}>{t("review.cancel")}</button>
    </div>}
  </div>;
}
