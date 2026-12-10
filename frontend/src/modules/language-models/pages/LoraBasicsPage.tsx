import { useState, type ReactNode } from 'react';

import { useModuleState } from '../../../app/AppStateContext';
import { Card, PageHeader, Section } from '../../../components/Card';
import { Details } from '../../../components/Details';
import { NumberField } from '../../../components/NumberField';
import { Quiz } from '../../../components/Quiz';
import { ModeBadge } from '../../../components/Results';
import { ApiErrorState, EmptyState, LoadingState, StatusMessage } from '../../../components/StatusMessage';
import { useApiAction } from '../../../hooks/useApiAction';
import { calculateLora } from '../api';
import { BeginnerRound } from '../lab/BeginnerRound';
import { ListboxSelect } from '../lab/ListboxSelect';
import { CalcResults } from '../lab/CalcResults';
import { CalculatorDevView, type FormulaLine } from '../lab/CalculatorDevView';
import { DEFAULT_FORM, parseForm, sameInputs } from '../lab/calcForm';
import { PlaybackProvider } from '../lab/playback';
import { WhyAdapter } from '../lab/WhyAdapter';
import { useLab } from '../lab/LabContext';
import { LoraVideo } from '../lab/LoraVideo';
import { byLevel } from '../lab/levels';
import { M, MathBlock, Rich } from '../lab/Math';
import { MatrixShapes } from '../MatrixVisual';
import type { LoraForm } from '../types';

// Fallback for the matrix diagram while the form is invalid; derived from the defaults.
/**
 * calculateLora, but a response that arrives after its request was aborted (by Reset calculator
 * or a newer run) is dropped, so it cannot repopulate cleared Results or run history.
 */
const calculateLoraFresh: typeof calculateLora = (input, signal) =>
  calculateLora(input, signal).then((res) => {
    if (signal?.aborted) throw new DOMException('Request superseded', 'AbortError');
    return res;
  });

const DEFAULT_SHAPES = { d_in: Number(DEFAULT_FORM.d_in), d_out: Number(DEFAULT_FORM.d_out), rank: Number(DEFAULT_FORM.rank) };

export default function LoraBasicsPage() {
  const [form, setForm] = useModuleState<LoraForm>('lm.form', DEFAULT_FORM);
  const [showErrors, setShowErrors] = useModuleState('lm.showErrors', false);
  const { state, data, run, reset } = useApiAction('lm.calc', calculateLoraFresh);
  const { level, setPage } = useLab();
  const lvl = level ?? 'student';
  const beginner = lvl === 'beginner';
  const researcher = lvl === 'researcher';

  const { input, errors } = parseForm(form);
  const visibleErrors = showErrors ? errors : {};
  const stale = data && input && !sameInputs(data.inputs, input);

  const update = (key: keyof LoraForm) => (value: string) => setForm((f) => ({ ...f, [key]: value }));

  const submit = () => {
    setShowErrors(true);
    if (input) void run(input);
  };

  const shapes = data?.inputs ?? input ?? DEFAULT_SHAPES;
  const [highlight, setHighlight] = useState<FormulaLine | null>(null);
  // One reset for the whole experiment: Settings, Results, highlights, and (via resetSignal) the
  // Developer View's draft, errors, run history and activity. It does not run a calculation.
  const [resetSignal, setResetSignal] = useState(0);
  const resetCalculator = () => {
    reset(); // aborts any in-flight calculation and clears Results
    setForm(DEFAULT_FORM);
    setShowErrors(false);
    setHighlight(null);
    setResetSignal((n) => n + 1);
  };
  const [roundCodeSlot, setRoundCodeSlot] = useState<HTMLDivElement | null>(null);

  return (
    <div className="page lm-learn-page">
      <PageHeader
        eyebrow="Module 1 · Language models"
        accent="var(--accent-language-models)"
        title={
          <>
            Federated fine-tuning with LoRA
            <br />
            (Low-Rank Adaptation)
          </>
        }
        lead={
          <>
            A large language model can contain billions of parameters. Instead of updating the entire model's parameters, LoRA allows each client to keep the
            original model weights frozen and train a small set of parameters called{' '}
            <span style={{ color: 'var(--color-orange-text)' }}>low-rank adapters.</span> These adapters are sent to a central server for aggregation, keeping
            training data local while reducing computational and communication costs.
          </>
        }
      />

      <PlaybackProvider>
        <div className="grid-2 lm-animation-grid">
          <Card title="Full Fine-tuning vs. LoRA fine tuning" subtitle="One example layer: 1,024 × 1,024 at rank 8.">
            <WhyAdapter />
          </Card>
          <BeginnerRound
            title="One round of Federated Learning with LoRA"
            subtitle="See how two clients train LoRA adapters on their own data and how the server combines them into one shared adapter."
            codeSlot={roundCodeSlot}
          />
        </div>
      </PlaybackProvider>
      {/* Round code (rendered by BeginnerRound): full width, below both animations. */}
      <div ref={setRoundCodeSlot} className="lm-rc-slot" />

      <Card title="Three key concepts" className="lm-three-parts">
        {beginner ? (
          <div className="prose">
            <p>
              <strong>Freeze the pretrained model.</strong> All clients start with the same pretrained language model and keep its original parameters
              unchanged.
            </p>
            <p>
              <strong>Train lightweight adapters.</strong> Each client uses its local data to train a small set of additional parameters through LoRA, like
              adding notes to a textbook without rewriting its original content.
            </p>
            <p>
              <strong>Aggregate and share knowledge.</strong> Clients send their trained adapters to a central server, which combines them into a global adapter
              and distributes it back to the clients. This enables collaborative learning without sharing raw training data.
            </p>
          </div>
        ) : (
          <>
            <div className="prose">
              <p>
                <strong>Frozen base model.</strong> Every client starts from the same pretrained model. Its weights stay fixed.
              </p>
              <p>
                <strong>Trainable adapters.</strong> For a weight matrix <M tex="W" />, LoRA learns two thin matrices <M tex="B" /> and <M tex="A" />. Their
                product <M tex="BA" /> is a small correction added to <M tex="W" />.
              </p>
              <p>
                <strong>Federated rounds.</strong> Clients train adapters on private text. The server aggregates them and sends the result back.
              </p>
            </div>
            <Details summary="Technical details">
              {researcher ? (
                <>
                  <p>
                    <strong>Low-rank parameterization.</strong> LoRA constrains the weight update of a pretrained model to a low-rank subspace by factorizing
                    the update into two trainable matrices:
                  </p>
                  <MathBlock tex="W'=W_0+\Delta W, \qquad \Delta W=\frac{\alpha}{r}BA" />
                  <p>The forward computation becomes:</p>
                  <MathBlock tex="h=W_0x+\frac{\alpha}{r}BAx" />
                  <p>Rather than optimizing the entire weight matrix, LoRA learns a constrained update while preserving the pretrained parameters.</p>

                  <p>
                    <strong>Gradient computation.</strong> During backpropagation, gradients are computed for <M tex="A" /> and <M tex="B" />, while
                    <M tex="W_0" /> remains frozen. Let <M tex="g=\frac{\partial\mathcal{L}}{\partial h}" /> denote the gradient of the loss with respect to the
                    layer output. For a single input vector:
                  </p>
                  <MathBlock tex="\frac{\partial\mathcal{L}}{\partial B}=\frac{\alpha}{r}g(Ax)^T" />
                  <MathBlock tex="\frac{\partial\mathcal{L}}{\partial A}=\frac{\alpha}{r}B^Tgx^T" />
                  <p>
                    Since <M tex="B" /> is initialized to zero, the initial gradient of <M tex="A" /> is also zero, while <M tex="B" /> can receive a nonzero
                    gradient. Once <M tex="B" /> is updated, both matrices can receive nonzero gradients. Initializing both matrices to zero would prevent the
                    adapter from learning through standard gradient descent.
                  </p>

                  <p>
                    <strong>Rank constraint and expressive capacity.</strong> The rank of the learned weight update satisfies:
                  </p>
                  <MathBlock tex="\operatorname{rank}(\Delta W)\leq\min\big(\operatorname{rank}(B),\operatorname{rank}(A)\big)\leq r" />
                  <p>
                    The configured rank <M tex="r" /> determines the maximum expressive capacity in terms of matrix rank, but it does not guarantee that all
                    available rank dimensions are utilized.
                  </p>

                  <p>
                    <strong>Actual rank vs. effective rank.</strong> Using singular value decomposition (SVD), the learned weight update can be expressed as:
                  </p>
                  <MathBlock tex="\Delta W=U\Sigma V^T" />
                  <p>where</p>
                  <MathBlock tex="\Sigma=\operatorname{diag}(\sigma_1,\sigma_2,\ldots)" />
                  <p>The singular values describe the strength of different directions in the learned update.</p>
                  <ul>
                    <li>
                      <strong>Configured rank:</strong> The maximum rank specified by <M tex="r" />.
                    </li>
                    <li>
                      <strong>Actual rank:</strong> The number of nonzero singular values.
                    </li>
                    <li>
                      <strong>Effective rank:</strong> A measure of the number of significant directions, based on a chosen criterion.
                    </li>
                  </ul>
                  <p>For example, a threshold-based effective rank can be defined as:</p>
                  <MathBlock tex="r_{\text{eff}}=\sum_i\mathbf{1}(\sigma_i>\tau)" />
                  <p>
                    where <M tex="\tau" /> is a chosen threshold. Even when the actual rank equals <M tex="r" />, small singular values may indicate that some
                    adaptation directions contribute relatively little.
                  </p>

                  <p>
                    <strong>Scaling and optimization.</strong> The scaling factor <M tex="\alpha/r" /> controls the magnitude of the adapter's contribution to
                    the layer output and influences gradient magnitudes. Changing <M tex="r" /> while keeping <M tex="\alpha" /> fixed changes both the adapter
                    capacity and its scaling, making rank and scaling important hyperparameters to evaluate together.
                  </p>

                  <p>
                    <strong>Adapter placement in Transformers.</strong> LoRA can be applied to different weight matrices within a Transformer, including the
                    query, key, value, and output projections of the attention mechanism:
                  </p>
                  <MathBlock tex="W_Q,\quad W_K,\quad W_V,\quad W_O" />
                  <p>
                    It can also be applied to feedforward network projections. The choice of target layers affects adaptation capacity, trainable parameter
                    count, memory consumption, and downstream performance.
                  </p>

                  <p>
                    <strong>Weight merging during inference.</strong> After training, the learned adapter can be merged into the pretrained weight matrix:
                  </p>
                  <MathBlock tex="W_{\text{merged}}=W_0+\frac{\alpha}{r}BA" />
                  <p>The adapted layer then computes:</p>
                  <MathBlock tex="h=W_{\text{merged}}x" />
                  <p>This eliminates the need for separate adapter matrix multiplications during inference when merging is supported.</p>

                  <p>
                    <strong>Implications for federated learning.</strong> Although LoRA reduces the number of parameters exchanged between clients and the
                    server, its factorized representation introduces additional aggregation challenges. Preserving the learned weight updates, accommodating
                    heterogeneous client ranks, and controlling global adapter rank are important considerations in federated LoRA methods.
                  </p>
                </>
              ) : (
                <>
                  <MathBlock tex="h = W_0 x + \frac{\alpha}{r} BAx" />
                  <p>where</p>
                  <MathBlock tex="W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}" />
                  <MathBlock tex="B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}" />
                  <p>
                    Here, <M tex="r" /> is the LoRA rank, and <M tex="\alpha" /> is a scaling hyperparameter that controls the contribution of the learned
                    update.
                  </p>
                  <p>
                    <strong>Initialization and training.</strong> The pretrained weight matrix <M tex="W_0" /> remains frozen throughout training. Matrix{' '}
                    <M tex="A" /> is randomly initialized, while <M tex="B" /> is initialized to zero, ensuring that <M tex="\Delta W = 0" /> at the beginning
                    of training. Only <M tex="A" /> and <M tex="B" /> are updated during backpropagation.
                  </p>
                  <p>
                    <strong>Parameter efficiency.</strong> Instead of training all <M tex="d_{\text{out}} \times d_{\text{in}}" /> parameters, LoRA trains only
                  </p>
                  <MathBlock tex="r(d_{\text{in}} + d_{\text{out}})" />
                  <p>parameters, reducing the number of trainable parameters and memory requirements.</p>
                  <p>
                    <strong>Rank constraint.</strong> The hyperparameter <M tex="r" /> determines the maximum possible rank of the learned weight update:
                  </p>
                  <MathBlock tex="\operatorname{rank}(BA) \leq r" />
                  <p>
                    A smaller rank improves parameter efficiency but may limit the expressive capacity of the adapter. A larger rank provides greater
                    flexibility at the cost of additional trainable parameters.
                  </p>
                  <p>
                    <strong>Connection to federated learning.</strong> Since the pretrained weights remain frozen, clients only need to exchange their LoRA
                    adapters rather than the entire model. This significantly reduces communication costs while allowing clients to collaboratively fine-tune a
                    shared language model using their local datasets. Different adapter aggregation strategies are explored in the following sections.
                  </p>
                </>
              )}
            </Details>
          </>
        )}
      </Card>

      <LoraVideo />

      <Section
        title="Explore communication costs"
        intro={byLevel<ReactNode>(lvl, {
          beginner: (
            <>
              Adjust the adapter size and the number of participating clients, then click <strong>Calculate</strong> to see how much data is transmitted during federated fine-tuning.
            </>
          ),
          student: (
            <>
              Adjust the layer dimensions, LoRA rank, and federation settings, then click <strong>Calculate</strong> to explore the communication cost per client.
            </>
          ),
          researcher: 'Adjust the layer dimensions, LoRA rank, and federation settings to explore the number of trainable parameters and communication costs for a single adapted weight matrix.',
        })}
      >
        <div className="workbench lm-calculator-inputs">
          <Card title="Settings" as="div">
            <form
              className="form lm-calculator-form"
              noValidate
              onSubmit={(e) => {
                e.preventDefault();
                submit();
              }}
            >
              {!beginner && (
                <>
                  <NumberField label={<>Input dim. <M tex="d_{\text{in}}" /></>} value={form.d_in} onChange={update('d_in')} min={1} max={16384} error={visibleErrors.d_in} />
                  <NumberField label={<>Output dim. <M tex="d_{\text{out}}" /></>} value={form.d_out} onChange={update('d_out')} min={1} max={16384} error={visibleErrors.d_out} />
                </>
              )}
              <NumberField
                label={beginner ? 'Adapter size' : <>LoRA rank limit <M tex="r" /></>}
                value={form.rank}
                onChange={update('rank')}
                min={1}
                max={1024}
                error={visibleErrors.rank}
                hint={beginner ? 'Bigger adapters can learn more but cost more to send.' : 'must not exceed the smaller of the input and output dimensions.'}
              />
              {!beginner && (
                <ListboxSelect
                  label="Bytes per parameter"
                  value={form.bytes_per_param}
                  onChange={update('bytes_per_param')}
                  options={[
                    { value: '4', label: '4 bytes · fp32' },
                    { value: '2', label: '2 bytes · fp16 / bf16' },
                    { value: '1', label: '1 byte · int8' },
                  ]}
                />
              )}
              <NumberField
                label={beginner ? 'Clients' : 'Participating clients'}
                value={form.clients}
                onChange={update('clients')}
                min={1}
                max={1000}
                error={visibleErrors.clients}
              />
              <NumberField label="Communication rounds" value={form.rounds} onChange={update('rounds')} min={1} max={1000} error={visibleErrors.rounds} />
              <div className="btn-row">
                <button type="submit" className="btn btn-primary" disabled={state.status === 'loading'}>
                  {state.status === 'loading' ? 'Calculating…' : 'Calculate'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={resetCalculator}
                >
                  Reset calculator
                </button>
              </div>
            </form>
          </Card>

          <div className="lm-calc-side">
            <Card title={beginner ? 'The model and the adapter' : 'Matrix shapes'} subtitle={beginner ? 'The base model stays fixed. Only the adapter is trained.' : 'W stays frozen while A and B are trained.'} as="div">
              <div className="lm-calculator-preview">
                <MatrixShapes dIn={shapes.d_in} dOut={shapes.d_out} rank={Math.min(shapes.rank, shapes.d_in, shapes.d_out)} />
                <ul className="legend">
                  <li>
                    <span className="swatch" style={{ background: 'var(--color-border)', border: '1px solid var(--color-chart-gray)' }} /> Frozen · not uploaded each round
                  </li>
                  <li>
                    <span className="swatch" style={{ background: 'var(--color-yellow)', border: '1px solid var(--color-ink)' }} /> A and B · trained and exchanged
                  </li>
                </ul>
              </div>
            </Card>
            <CalculatorDevView
              form={form}
              level={lvl}
              data={data ?? null}
              current={Boolean(data && input && !stale)}
              loading={state.status === 'loading'}
              highlight={highlight}
              onHighlight={setHighlight}
              onApply={(next, nextInput) => {
                setForm(next);
                setShowErrors(false);
                void run(nextInput);
              }}
              onOpenDesign={() => setPage(3)}
              resetSignal={resetSignal}
            />
          </div>
        </div>

        <div
          className="lm-calc-results"
          data-hl-target={highlight === 'trainable' && beginner ? 'trainable-bar' : (highlight ?? undefined)}
        >
          <Card
            title="Results"
            actions={
              data && (
                <span className="lm-results-actions">
                  {/* Results live in memory only (useApiAction); a page refresh clears them. */}
                  <span className="small muted">Results clear when you refresh</span>
                  <ModeBadge mode={data.mode} />
                </span>
              )
            }
            as="div"
          >
            {state.status === 'loading' && <LoadingState />}
            {state.status === 'error' && <ApiErrorState error={state.error} onRetry={submit} />}
            {state.status === 'idle' && !data && <EmptyState>Press Calculate to see parameter counts and data volumes.</EmptyState>}
            {stale && state.status !== 'loading' && (
              <StatusMessage tone="warning">Settings changed since the last calculation. Press Calculate to update.</StatusMessage>
            )}
            {data && <CalcResults data={data} level={lvl} />}
          </Card>
        </div>
      </Section>

      <Quiz
        question="In federated LoRA fine-tuning, which parameters does each client train and send to the server?"
        options={[
          { id: 'full', label: 'All weights of the base model', feedback: 'The base model stays frozen. Sending it every round is exactly the cost LoRA avoids.' },
          {
            id: 'adapters',
            label: 'Only the low-rank adapter matrices A and B',
            correct: true,
            feedback: 'Right. Clients train and exchange only A and B; W stays frozen and identical on every client.',
          },
          { id: 'data', label: 'Their private training text', feedback: 'Raw data never leaves the client in federated learning. Only model updates are shared.' },
          { id: 'both', label: 'A, B and the updated W', feedback: 'W is never updated in LoRA, so there is nothing to send for it.' },
        ]}
        explanation={
          <Rich text="Because $A$ and $B$ together are $r(d_{\text{in}} + d_{\text{out}})$ numbers, the update grows with the rank instead of with $d_{\text{in}} \times d_{\text{out}}$." />
        }
      />

    </div>
  );
}
