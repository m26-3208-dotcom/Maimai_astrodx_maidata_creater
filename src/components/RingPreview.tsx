import { useEffect, useRef } from 'react';
import type { ParsedNoteEvent, TouchSensorTarget } from '../lib/chartGenerator';

interface RingPreviewProps {
  events: ParsedNoteEvent[];
  currentTime: number;
  bgUrl: string | null;
  difficultyLabel: string;
  level: number;
}

const BUTTON_ANGLES = Array.from({ length: 8 }, (_, idx) => {
  const deg = -90 + 22.5 + idx * 45;
  return (deg * Math.PI) / 180;
});

function getTouchPosition(
  target: TouchSensorTarget,
  cx: number,
  cy: number,
  ringRadius: number
): { x: number; y: number } {
  if (target.zone === 'C') {
    return { x: cx, y: cy };
  }
  const idx = Math.max(0, Math.min(7, target.sector - 1));
  // A/B align with buttons 1..8 (22.5 + idx*45); D/E sit between buttons (idx*45)
  const degOffset = target.zone === 'D' || target.zone === 'E' ? idx * 45 : 22.5 + idx * 45;
  const angle = ((-90 + degOffset) * Math.PI) / 180;
  const radiusFactor =
    target.zone === 'A'
      ? 0.84
      : target.zone === 'D'
        ? 0.78
        : target.zone === 'B'
          ? 0.52
          : 0.44;
  return {
    x: cx + Math.cos(angle) * ringRadius * radiusFactor,
    y: cy + Math.sin(angle) * ringRadius * radiusFactor,
  };
}

export function RingPreview({
  events,
  currentTime,
  bgUrl,
  difficultyLabel,
  level,
}: RingPreviewProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgImageRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!bgUrl) {
      bgImageRef.current = null;
      return;
    }
    const img = new Image();
    img.src = bgUrl;
    img.onload = () => {
      bgImageRef.current = img;
    };
  }, [bgUrl]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = 380;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
      canvas.width = size * dpr;
      canvas.height = size * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size, size);

    const cx = size / 2;
    const cy = size / 2;
    const ringRadius = 148;
    const innerSpawnRadius = 34;
    const approachWindow = 0.72;

    ctx.beginPath();
    ctx.arc(cx, cy, ringRadius + 24, 0, Math.PI * 2);
    ctx.fillStyle = '#0F172A';
    ctx.fill();

    if (bgImageRef.current) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
      ctx.clip();
      ctx.globalAlpha = 0.34;
      const img = bgImageRef.current;
      const scale = Math.max((ringRadius * 2) / img.width, (ringRadius * 2) / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, cx - dw / 2, cy - dh / 2, dw, dh);
      ctx.restore();
    }

    // Outer judgment ring + inner B/E sensor guide ring
    ctx.beginPath();
    ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, ringRadius * 0.5, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, innerSpawnRadius, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    BUTTON_ANGLES.forEach((angle, idx) => {
      const bx = cx + Math.cos(angle) * ringRadius;
      const by = cy + Math.sin(angle) * ringRadius;

      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(angle) * innerSpawnRadius, cy + Math.sin(angle) * innerSpawnRadius);
      ctx.lineTo(bx, by);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(bx, by, 7, 0, Math.PI * 2);
      ctx.fillStyle = '#1E293B';
      ctx.fill();
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.65)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        String(idx + 1),
        cx + Math.cos(angle) * (ringRadius + 16),
        cy + Math.sin(angle) * (ringRadius + 16)
      );
    });

    for (const ev of events) {
      const dt = ev.time - currentTime;
      if (dt < -0.16 || dt > approachWindow) continue;

      const progress = Math.max(0, Math.min(1.08, 1 - dt / approachWindow));
      const r = innerSpawnRadius + (ringRadius - innerSpawnRadius) * progress;
      const hitFlash = dt <= 0.04 && dt >= -0.12;

      const primaryColor = ev.isBreak
        ? '#F97316'
        : ev.isEach
          ? '#FACC15'
          : ev.isSlide
            ? '#38BDF8'
            : '#F472B6';

      if (ev.isSlide && ev.buttons[0] && ev.slideTargets.length > 0) {
        const a1 = BUTTON_ANGLES[ev.buttons[0] - 1];
        ev.slideTargets.forEach((targetBtn) => {
          const a2 = BUTTON_ANGLES[targetBtn - 1];
          if (a1 === undefined || a2 === undefined) return;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(a1) * ringRadius, cy + Math.sin(a1) * ringRadius);
          ctx.lineTo(cx + Math.cos(a2) * ringRadius, cy + Math.sin(a2) * ringRadius);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
          ctx.lineWidth = 3;
          ctx.setLineDash([6, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        });
      }

      // Touch Notes & Touch Holds (A/B/C/D/E sensors)
      ev.touches.forEach((touch) => {
        const pos = getTouchPosition(touch, cx, cy, ringRadius);
        const touchScale = Math.max(0.45, Math.min(1.0, progress));
        const baseRadius = touch.zone === 'C' ? 20 : 14;
        const tr = baseRadius * touchScale;

        // Touch Hold diamond/hexagon enclosure
        if (touch.isHold) {
          ctx.beginPath();
          for (let k = 0; k < 4; k++) {
            const a = (k * Math.PI) / 2;
            const px = pos.x + Math.cos(a) * (tr + 6);
            const py = pos.y + Math.sin(a) * (tr + 6);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fillStyle = hitFlash ? 'rgba(56, 189, 248, 0.35)' : 'rgba(14, 165, 233, 0.16)';
          ctx.fill();
          ctx.strokeStyle = '#38BDF8';
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }

        // Firework outer aura
        if (touch.isFirework) {
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, tr + 9, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(250, 204, 21, 0.75)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        ctx.beginPath();
        ctx.arc(pos.x, pos.y, tr, 0, Math.PI * 2);
        ctx.fillStyle = hitFlash ? 'rgba(186, 230, 253, 0.5)' : 'rgba(15, 23, 42, 0.85)';
        ctx.fill();
        ctx.strokeStyle = ev.isEach ? '#FACC15' : '#38BDF8';
        ctx.lineWidth = 2.5;
        ctx.stroke();

        ctx.fillStyle = '#E0F2FE';
        ctx.font = '700 9px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const label = touch.zone === 'C' ? (touch.isHold ? 'Ch' : 'C') : `${touch.zone}${touch.sector}`;
        ctx.fillText(label, pos.x, pos.y);
      });

      // Outer button notes
      ev.buttons.forEach((btnNum) => {
        const angle = BUTTON_ANGLES[btnNum - 1];
        if (angle === undefined) return;
        const nx = cx + Math.cos(angle) * r;
        const ny = cy + Math.sin(angle) * r;

        if (ev.isEx) {
          ctx.beginPath();
          ctx.arc(nx, ny, 16, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(254, 240, 138, 0.9)';
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(nx, ny, ev.isHold ? 13 : 11, 0, Math.PI * 2);
        ctx.fillStyle = hitFlash ? '#FFFFFF' : '#0F172A';
        ctx.fill();
        ctx.strokeStyle = primaryColor;
        ctx.lineWidth = ev.isBreak ? 4 : 3;
        ctx.stroke();

        if (hitFlash) {
          ctx.beginPath();
          ctx.arc(
            cx + Math.cos(angle) * ringRadius,
            cy + Math.sin(angle) * ringRadius,
            18,
            0,
            Math.PI * 2
          );
          ctx.strokeStyle = primaryColor;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });
    }

    ctx.fillStyle = 'rgba(248, 250, 252, 0.62)';
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${difficultyLabel} Lv.${level}`, cx, cy + 28);

    ctx.restore();
  }, [events, currentTime, bgUrl, difficultyLabel, level]);

  return (
    <div className="flex flex-col items-center justify-center">
      <canvas
        ref={canvasRef}
        className="w-[340px] h-[340px] sm:w-[380px] sm:h-[380px] rounded-full"
        aria-label="maimai 8-button and touch sensor chart ring preview"
      />
    </div>
  );
}
