import type {ReactNode} from 'react';
import {AbsoluteFill} from 'remotion';
import {COLORS, LAYOUT, TYPOGRAPHY} from '../design-system/tokens';

export const Canvas = ({children, fixture}: {children: ReactNode; fixture: boolean}) => (
  <AbsoluteFill style={{backgroundColor: COLORS.background, color: COLORS.gray, fontFamily: TYPOGRAPHY.family, overflow: 'hidden'}}>
    <svg width="1920" height="1080" style={{position: 'absolute', inset: 0, opacity: 0.15}}>
      <defs><pattern id="dots" width="42" height="42" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.5" fill={COLORS.grayDark}/></pattern></defs>
      <rect width="100%" height="100%" fill="url(#dots)"/>
    </svg>
    <div style={{position: 'absolute', inset: `${LAYOUT.safeY}px ${LAYOUT.safeX}px`}}>{children}</div>
    {fixture ? <div style={{position: 'absolute', right: 32, top: 28, color: COLORS.orange, fontSize: 18, letterSpacing: 2}}>FIXTURE · DONNÉES ILLUSTRATIVES</div> : null}
  </AbsoluteFill>
);

export const Title = ({eyebrow, children}: {eyebrow: string; children: ReactNode}) => <div>
  <div style={{fontSize: 18, color: COLORS.primary, letterSpacing: 4, textTransform: 'uppercase', marginBottom: 14}}>{eyebrow}</div>
  <div style={{fontSize: TYPOGRAPHY.title, fontWeight: 700, color: COLORS.white, letterSpacing: -3}}>{children}</div>
</div>;

export const Panel = ({children, style}: {children: ReactNode; style?: React.CSSProperties}) => <div style={{background: `${COLORS.surface}F2`, border: `1px solid ${COLORS.primary}44`, borderRadius: LAYOUT.radius, padding: 30, ...style}}>{children}</div>;
