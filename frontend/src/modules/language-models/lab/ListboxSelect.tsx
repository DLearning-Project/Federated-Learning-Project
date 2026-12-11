import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';

import { ChevronIcon } from '../../../components/Icons';

/**
 * Select-only combobox (WAI-ARIA APG pattern) for the Language Models module.
 *
 * A native <select> lets the operating system place its popup; on macOS the menu opens over the
 * field and covers its label. This control keeps the menu anchored just below the field.
 *
 * Keyboard: ↓/↑/Enter/Space open; ↓/↑/Home/End move; Enter/Space choose; Escape closes without
 * changing the value; Tab chooses the highlighted option and moves on; typing jumps to an option.
 */
export interface ListboxOption {
  value: string;
  label: string;
}

export function ListboxSelect({ label, value, options, onChange }: { label: string; value: string; options: ListboxOption[]; onChange: (value: string) => void }) {
  const id = useId();
  const labelId = `${id}-label`;
  const listId = `${id}-list`;
  const optionId = (i: number) => `${id}-opt-${i}`;
  const [open, setOpen] = useState(false);
  const selected = Math.max(
    0,
    options.findIndex((o) => o.value === value),
  );
  const [active, setActive] = useState(selected);
  const boxRef = useRef<HTMLDivElement>(null);
  const comboRef = useRef<HTMLDivElement>(null);

  const openAt = (i: number) => {
    setActive(Math.min(options.length - 1, Math.max(0, i)));
    setOpen(true);
  };
  const choose = (i: number) => {
    if (options[i] && options[i].value !== value) onChange(options[i].value);
    setOpen(false);
  };

  // Close when focus or a pointer press lands outside the control.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!boxRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [open]);

  // Keep the highlighted option visible in the menu.
  useEffect(() => {
    if (open) document.getElementById(optionId(active))?.scrollIntoView({ block: 'nearest' });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, active]);

  const typeahead = (key: string) => {
    const start = open ? active + 1 : selected + 1;
    for (let k = 0; k < options.length; k++) {
      const i = (start + k) % options.length;
      if (options[i].label.toLowerCase().startsWith(key.toLowerCase())) return i;
    }
    return -1;
  };

  const onKeyDown = (e: KeyboardEvent) => {
    const last = options.length - 1;
    if (!open) {
      if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(e.key)) {
        e.preventDefault();
        openAt(selected);
      } else if (e.key === 'Home' || e.key === 'End') {
        e.preventDefault();
        openAt(e.key === 'Home' ? 0 : last);
      } else if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) {
        const i = typeahead(e.key);
        if (i >= 0) openAt(i);
      }
      return;
    }
    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault();
        if (e.altKey) choose(active);
        else setActive(Math.min(last, active + 1));
        break;
      case 'ArrowUp':
        e.preventDefault();
        if (e.altKey) choose(active);
        else setActive(Math.max(0, active - 1));
        break;
      case 'Home':
        e.preventDefault();
        setActive(0);
        break;
      case 'End':
        e.preventDefault();
        setActive(last);
        break;
      case 'Enter':
      case ' ':
        e.preventDefault();
        choose(active);
        break;
      case 'Escape':
        e.preventDefault();
        setOpen(false);
        break;
      case 'Tab':
        choose(active);
        break;
      default:
        if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) {
          const i = typeahead(e.key);
          if (i >= 0) setActive(i);
        }
    }
  };

  return (
    <div className="field">
      <span id={labelId} className="field-label" onClick={() => comboRef.current?.focus()}>
        {label}
      </span>
      <div ref={boxRef} className="lm-listbox">
        <div
          ref={comboRef}
          role="combobox"
          tabIndex={0}
          className="select lm-listbox-button"
          aria-labelledby={labelId}
          aria-haspopup="listbox"
          aria-controls={listId}
          aria-expanded={open}
          aria-activedescendant={open ? optionId(active) : undefined}
          onClick={() => (open ? setOpen(false) : openAt(selected))}
          onKeyDown={onKeyDown}
        >
          <span className="lm-listbox-value">{options[selected]?.label}</span>
          <ChevronIcon className="lm-listbox-chevron" aria-hidden />
        </div>
        <ul id={listId} role="listbox" aria-labelledby={labelId} className="lm-listbox-menu" hidden={!open} tabIndex={-1}>
          {options.map((o, i) => (
            <li
              key={o.value}
              id={optionId(i)}
              role="option"
              aria-selected={i === selected}
              data-active={open && i === active ? 'true' : undefined}
              className="lm-listbox-option"
              onPointerDown={(e) => e.preventDefault()}
              onPointerEnter={() => setActive(i)}
              onClick={() => {
                choose(i);
                comboRef.current?.focus();
              }}
            >
              {o.label}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
