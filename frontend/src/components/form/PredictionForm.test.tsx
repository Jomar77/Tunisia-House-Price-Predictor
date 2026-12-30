// @vitest-environment jsdom
// #21: the result card shows the range, and the API's messages sit next to their field.
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { PredictionForm } from './PredictionForm';

const METADATA = {
  numeric_features: ['area', 'rooms', 'bathrooms', 'age'],
  supported_locations: ['Hammamet', 'La Marsa'],
  model_version: 'test',
  n_features: 6,
  currency: 'EUR',
};

function mockApi(predict: { status: number; body: unknown }) {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    const reply = url.endsWith('/metadata') ? { status: 200, body: METADATA } : predict;
    return new Response(JSON.stringify(reply.body), {
      status: reply.status,
      headers: { 'Content-Type': 'application/json' },
    });
  }));
}

async function submit(location = 'Hammamet') {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <PredictionForm />
    </QueryClientProvider>,
  );
  const select = await screen.findByLabelText('Location');
  fireEvent.change(select, { target: { value: location } });
  fireEvent.click(screen.getByRole('button', { name: /predict price/i }));
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(cleanup);

test('a success shows the estimate, the 90% range and the currency from the API', async () => {
  mockApi({
    status: 200,
    body: {
      predicted_price: 250000, price_low: 115000, price_high: 473000, currency: 'TND',
      location_used: 'Hammamet', location_matched: true,
      inputs: { area: 100, rooms: 3, bathrooms: 2, age: 5, location: 'Hammamet' },
    },
  });
  await submit();
  const result = await screen.findByRole('region', { name: /estimated price/i });
  expect(result.textContent).toMatch(/TND\s*250,000/);
  expect(result.textContent).toMatch(/90%/);
  expect(result.textContent).toMatch(/TND\s*115,000/);
  expect(result.textContent).toMatch(/TND\s*473,000/);
});

test("a 422 out-of-range answer shows the API's message next to that field", async () => {
  const detail = 'area must be between 51 and 1120, the range the model was trained on';
  mockApi({ status: 422, body: { detail } });
  await submit();
  const area = screen.getByLabelText('Area (m²)');
  await waitFor(() => expect(area.getAttribute('aria-invalid')).toBe('true'));
  const message = document.getElementById(area.getAttribute('aria-describedby')!);
  expect(message?.textContent).toContain(detail);
});

test('an unknown location shows a note next to the location field', async () => {
  mockApi({
    status: 200,
    body: {
      predicted_price: 180000, price_low: 90000, price_high: 330000, currency: 'TND',
      location_used: 'other', location_matched: false,
      inputs: { area: 100, rooms: 3, bathrooms: 2, age: 5, location: 'other' },
    },
  });
  await submit('other');
  const select = screen.getByLabelText('Location');
  await waitFor(() => expect(select.getAttribute('aria-describedby')).toBeTruthy());
  const note = document.getElementById(select.getAttribute('aria-describedby')!);
  expect(note?.textContent).toMatch(/doesn't know this area/i);
});

test('no cold-start messages: the homelab API does not sleep', async () => {
  mockApi({ status: 200, body: {} });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PredictionForm />
    </QueryClientProvider>,
  );
  expect(document.body.textContent).not.toMatch(/cold start|warming up/i);
  await screen.findByLabelText('Location');
});

test("FastAPI's validation list also lands on its field, announced, and clears when the field changes", async () => {
  mockApi({ status: 422, body: { detail: [{ loc: ['body', 'rooms'], msg: 'Input should be a valid number', type: 'float_parsing' }] } });
  await submit();
  const rooms = screen.getByLabelText('Rooms');
  await waitFor(() => expect(rooms.getAttribute('aria-invalid')).toBe('true'));
  const message = document.getElementById(rooms.getAttribute('aria-describedby')!);
  expect(message?.textContent).toBe('Input should be a valid number');
  expect(message?.getAttribute('role')).toBe('alert');
  fireEvent.change(rooms, { target: { value: '4' } });
  expect(rooms.getAttribute('aria-invalid')).toBeNull();
});

test('an API without location_matched (built before #45) still shows the chosen location', async () => {
  mockApi({
    status: 200,
    body: {
      predicted_price: 318514, currency: 'TND',
      inputs: { area: 100, rooms: 3, bathrooms: 2, age: 5, location: 'La Marsa' },
    },
  });
  await submit('La Marsa');
  const result = await screen.findByRole('region', { name: /estimated price/i });
  expect(result.textContent).toContain('Location: La Marsa');
  expect(document.body.textContent).not.toMatch(/doesn't know this area/i);
});

test("the form's own messages show: the browser's checks don't block the submit first", async () => {
  mockApi({ status: 200, body: {} });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PredictionForm />
    </QueryClientProvider>,
  );
  const area = await screen.findByLabelText('Area (m²)');
  expect(area.closest('form')?.noValidate).toBe(true);
  fireEvent.change(area, { target: { value: '5' } });
  fireEvent.change(screen.getByLabelText('Location'), { target: { value: 'Hammamet' } });
  fireEvent.click(screen.getByRole('button', { name: /predict price/i }));
  expect((await screen.findByRole('alert')).textContent).toMatch(/Area must be between 20 and 22000/);
});
