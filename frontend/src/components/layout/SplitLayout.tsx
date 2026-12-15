import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels';
import { StoryTabs } from '../story/StoryTabs';
import { PredictionForm } from '../form/PredictionForm';
import { useMediaQuery } from '../../hooks/useMediaQuery';

export function SplitLayout() {
  // Stack the panels on narrow screens. PanelGroup sets flex-direction inline,
  // so CSS alone can't switch it.
  const narrow = useMediaQuery('(max-width: 768px)');

  return (
    <PanelGroup
      key={narrow ? 'vertical' : 'horizontal'}
      direction={narrow ? 'vertical' : 'horizontal'}
      className="split-layout"
    >
      {/* Left Panel - Story/Documentation */}
      <Panel defaultSize={50} minSize={30} className="left-panel">
        <div className="panel-content">
          <StoryTabs />
        </div>
      </Panel>

      {/* Resize Handle */}
      <PanelResizeHandle className="resize-handle" />

      {/* Right Panel - Prediction Form */}
      <Panel defaultSize={50} minSize={30} className="right-panel">
        <div className="panel-content">
          <PredictionForm />
        </div>
      </Panel>
    </PanelGroup>
  );
}
