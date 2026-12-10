import './lab.css';
import { LabProvider, useLab } from './lab/LabContext';
import { LabToolbar } from './lab/LabToolbar';
import { TermDrawer } from './lab/TermDrawer';
import { Tutor } from './lab/Tutor';
import { WelcomeModal } from './lab/WelcomeModal';
import LoraBasicsPage from './pages/LoraBasicsPage';
import { MatrixLab } from './pages/MatrixLab';
import { DesignLab } from './pages/DesignLab';

/**
 * FLoRIST Learning Lab: a three-page path through the language-models module.
 * 1 Learn · 2 Compare · 3 Design. The Simulator (pages/SimulatorPage.tsx) is kept but not shown;
 * a saved page 4 opens page 3 (see LabContext).
 */
export default function LanguageModelsPage() {
  return (
    <LabProvider>
      <LabShell />
    </LabProvider>
  );
}

function LabShell() {
  const { page, level } = useLab();
  return (
    <div className={`lm-lab ${page > 1 ? 'lm-wide' : ''}`}>
      <LabToolbar />
      {page === 1 && <LoraBasicsPage />}
      {page === 2 && <MatrixLab design={false} />}
      {page === 3 && <DesignLab />}
      <TermDrawer />
      {level !== null && <Tutor />}
      {level === null && <WelcomeModal />}
    </div>
  );
}
