// @vitest-environment jsdom
// Crossing the 768px breakpoint must not remount the form and drop the estimate.
import { afterEach, expect, test, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { SplitLayout } from './SplitLayout';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test('the estimate survives a resize across 768px', async () => {
  let narrow = false;
  const listeners = new Set<() => void>();
  vi.stubGlobal('matchMedia', (query: string) => ({
    get matches() { return narrow; },
    media: query,
    addEventListener: (_: string, fn: () => void) => listeners.add(fn),
    removeEventListener: (_: string, fn: () => void) => listeners.delete(fn),
  }));
  vi.stubGlobal('fetch', vi.fn(async (url: string) => new Response(JSON.stringify(
    url.endsWith('/metadata')
      ? { numeric_features: ['area', 'rooms', 'bathrooms', 'age'], supported_locations: ['Hammamet'], model_version: 't', n_features: 5, currency: 'EUR' }
      : { predicted_price: 250000, price_low: null, price_high: null, currency: 'EUR', location_used: 'Hammamet', location_matched: true,
          inputs: { area: 100, rooms: 3, bathrooms: 2, age: 5, location: 'Hammamet' } },
  ), { status: 200, headers: { 'Content-Type': 'application/json' } })));
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });

  render(<QueryClientProvider client={new QueryClient()}><SplitLayout /></QueryClientProvider>);
  fireEvent.change(await screen.findByLabelText('Location'), { target: { value: 'Hammamet' } });
  fireEvent.click(screen.getByRole('button', { name: /predict price/i }));
  await screen.findByRole('region', { name: /estimated price/i });

  narrow = true;
  act(() => listeners.forEach((fn) => fn()));
  expect(screen.getByRole('region', { name: /estimated price/i })).toBeTruthy();
  expect(document.querySelector('[data-panel-group-direction]')?.getAttribute('data-panel-group-direction')).toBe('vertical');
});
