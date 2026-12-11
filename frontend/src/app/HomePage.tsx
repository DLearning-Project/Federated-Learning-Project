import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { PageHeader, Section } from '../components/Card';
import { ArrowRightIcon } from '../components/Icons';
import './HomePage.css';
import { MODULES } from './modules';
import { RoundExplorer } from './RoundExplorer';

export function HomePage() {
  return (
    <div className="page home-page">
      <PageHeader
        eyebrow="Course project · Federated learning"
        title="Learn how models train together without pooling data"
        lead="In federated learning, clients train a shared model using their own local data. They send model updates to a server, which combines them into a new version of the shared model."
      />

      <Section title="Federated learning foundations" intro="See how federated learning works, why it matters, and who benefits. Learn the key ideas you’ll use in the interactive modules.">
        <IntroVideo />
      </Section>

      <RoundExplorer />

      <Section title="Interactive modules">
        <div className="grid-3 home-modules">
          {MODULES.map((m) => (
            <Link key={m.id} to={m.path} className="card module-card">
              <span className="accent-line" style={{ background: m.accent }} aria-hidden />
              <h3>{m.title}</h3>
              <p className="muted">{m.summary}</p>
              <ul className="legend" aria-label="Topics">
                {m.topics.map((t) => (
                  <li key={t} className="badge">
                    {t}
                  </li>
                ))}
              </ul>
              <span className="card-link">
                Open module <ArrowRightIcon />
              </span>
            </Link>
          ))}
        </div>
      </Section>
    </div>
  );
}

/** Served from frontend/public/media, so Vite copies it into the production build unchanged. */
const INTRO_VIDEO = `${import.meta.env.BASE_URL}media/shared/federated_learning_intro.mp4`;
/** Frame at 0:24 ("The model travels to the data"): the global model on the server sending to three clients. */
const INTRO_POSTER = `${import.meta.env.BASE_URL}media/shared/federated_learning_intro_poster.jpg`;
const SPEEDS = [1, 1.5, 2] as const;

/**
 * Intro video. One original MP4 serves every speed: the selector only changes the player's
 * playbackRate, so playback continues from the same moment. Starts at 1x; nothing autoplays.
 */
function IntroVideo() {
  const ref = useRef<HTMLVideoElement>(null);
  const [rate, setRate] = useState<number>(1);

  // Keep the buttons in sync if the speed is changed from the browser's own controls.
  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const sync = () => setRate(video.playbackRate);
    video.addEventListener('ratechange', sync);
    return () => video.removeEventListener('ratechange', sync);
  }, []);

  const choose = (speed: number) => {
    const video = ref.current;
    if (!video) return;
    video.defaultPlaybackRate = speed; // also applies after the video ends and is replayed
    video.playbackRate = speed;
    setRate(speed);
  };

  return (
    <div className="home-video">
      <video
        ref={ref}
        controls
        preload="metadata"
        poster={INTRO_POSTER}
        playsInline
        width={1920}
        height={1080}
        aria-label="Federated learning foundations video"
        className="home-video-player"
      >
        <source src={INTRO_VIDEO} type="video/mp4" />
        Your browser cannot play this video. <a href={INTRO_VIDEO}>Download the video (MP4)</a>.
      </video>
      <div className="home-video-speed">
        <span id="intro-speed-label" className="small muted">
          Playback speed
        </span>
        <div className="segmented" role="group" aria-labelledby="intro-speed-label">
          {SPEEDS.map((speed) => (
            <button key={speed} type="button" aria-pressed={rate === speed} onClick={() => choose(speed)}>
              {speed}×
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
