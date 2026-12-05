import './acoustics.css';
import { PageHeader } from '../../components/Card';
import { AdvancedLevel } from './advanced/AdvancedLevel';
import { BeginnerLevel } from './beginner/BeginnerLevel';
import { IntermediateLevel } from './intermediate/IntermediateLevel';
import { LevelBar, useLevel, useWelcome, WelcomeDialog } from './levels';
import { DeveloperViewProvider } from './shared/DeveloperView';
import { useExperiments } from './shared/experiments';

/**
 * Module 2, underwater acoustics: "How can underwater listening stations collaboratively
 * learn to identify vessels without sharing their raw audio recordings?"
 *
 * Three learning levels mapped to Bloom's taxonomy (Beginner: remember & understand;
 * Intermediate: apply & analyze; Advanced: evaluate & create). Developer View is
 * available on every card. Measured results are trained offline and loaded from
 * GET /acoustics/experiments; nothing is trained in the browser or in a request.
 */
export default function AcousticsPage() {
  const [level, setLevel] = useLevel();
  const [welcome, setWelcome] = useWelcome();
  const experiments = useExperiments();
  const expState = { ...experiments.state, run: () => void experiments.run(undefined) };

  return (
    <DeveloperViewProvider>
      <div className="page ac-module">
        <PageHeader
          eyebrow="Module 02 · Underwater acoustics"
          accent="var(--accent-acoustics)"
          title="Learning beneath the surface"
          lead="How can underwater listening stations learn together to recognize vessels, without sending their raw recordings anywhere? Follow the path from sound to a shared model, with real recordings and real training runs."
        />
        <LevelBar level={level} setLevel={setLevel} onHelp={() => setWelcome(true)} />
        {level === 'beginner' && <BeginnerLevel setLevel={setLevel} experiments={experiments.data?.results} />}
        {level === 'intermediate' && <IntermediateLevel setLevel={setLevel} experiments={expState} />}
        {level === 'advanced' && <AdvancedLevel setLevel={setLevel} experiments={expState} />}
      </div>
      {welcome && (
        <WelcomeDialog
          level={level}
          onStart={(l) => {
            setLevel(l);
            setWelcome(false);
          }}
          onClose={() => setWelcome(false)}
        />
      )}
    </DeveloperViewProvider>
  );
}
