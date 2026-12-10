import { useEffect, useRef } from 'react';

import { ChevronIcon } from '../../../components/Icons';

const SRC = `${import.meta.env.BASE_URL}media/language-models/florist-lora-explainer.mp4`;

/**
 * Learn LoRA: collapsible overview video, closed by default. The video pauses when the section is
 * collapsed or the browser tab is hidden; leaving the Learn LoRA tab unmounts it.
 */
export function LoraVideo() {
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const onHide = () => {
      if (document.hidden) video.current?.pause();
    };
    document.addEventListener('visibilitychange', onHide);
    return () => {
      document.removeEventListener('visibilitychange', onHide);
      video.current?.pause();
    };
  }, []);

  return (
    <details
      className="card lm-dev lm-rc lm-video"
      onToggle={(e) => {
        if (!e.currentTarget.open) video.current?.pause();
      }}
    >
      <summary>
        <span className="lm-rc-summary">
          Watch the LoRA and FLoRIST overview <span className="lm-dev-tag">1 min</span>
        </span>
        <ChevronIcon className="chevron" />
      </summary>
      <div className="lm-dev-body">
        <video
          ref={video}
          className="lm-video-player"
          controls
          preload="metadata"
          playsInline
          width={1920}
          height={1080}
          aria-label="LoRA and FLoRIST overview video"
        >
          <source src={SRC} type="video/mp4" />
          Your browser cannot play this video.{' '}
          <a href={SRC} download>
            Download the overview video
          </a>
          .
        </video>
      </div>
    </details>
  );
}
