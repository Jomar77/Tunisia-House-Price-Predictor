/**
 * Main prediction form component.
 */
import { useState } from 'react';
import type { FormEvent } from 'react';
import { usePrediction } from '../../hooks/usePrediction';
import { useMetadata } from '../../hooks/useMetadata';
import { APIError } from '../../api/client';
import type { InputRange, NumericField, PredictionRequest } from '../../api/client';

// Used only until /metadata answers, or if the API is older than #4 and sends no ranges.
const FALLBACK_RANGES: Record<NumericField, InputRange> = {
  area: { min: 20, max: 22000 },
  rooms: { min: 1, max: 50 },
  bathrooms: { min: 1, max: 20 },
  age: { min: 0, max: 100 },
};

export function PredictionForm() {
  const { data: metadata, isLoading: metadataLoading } = useMetadata();
  const mutation = usePrediction();

  // The model's trained ranges come from /metadata, so the form and the API agree.
  const validationRanges: Record<NumericField, InputRange> = {
    ...FALLBACK_RANGES,
    ...metadata?.input_ranges,
  };

  const [formData, setFormData] = useState<PredictionRequest>({
    area: 100,
    rooms: 3,
    bathrooms: 2,
    age: 5,
    location: '',
  });
  const [validationError, setValidationError] = useState<string | null>(null);

  const validateForm = (data: PredictionRequest): string | null => {
    if (data.area < validationRanges.area.min || data.area > validationRanges.area.max) {
      return `Area must be between ${validationRanges.area.min} and ${validationRanges.area.max}.`;
    }
    if (data.rooms < validationRanges.rooms.min || data.rooms > validationRanges.rooms.max) {
      return `Rooms must be between ${validationRanges.rooms.min} and ${validationRanges.rooms.max}.`;
    }
    if (
      data.bathrooms < validationRanges.bathrooms.min ||
      data.bathrooms > validationRanges.bathrooms.max
    ) {
      return `Bathrooms must be between ${validationRanges.bathrooms.min} and ${validationRanges.bathrooms.max}.`;
    }
    if (data.age < validationRanges.age.min || data.age > validationRanges.age.max) {
      return `Age must be between ${validationRanges.age.min} and ${validationRanges.age.max}.`;
    }
    if (!data.location.trim()) {
      return 'Please select a location.';
    }
    return null;
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const error = validateForm(formData);
    if (error) {
      setValidationError(error);
      return;
    }
    setValidationError(null);
    mutation.mutate(formData);
  };

  const handleChange = (field: keyof PredictionRequest) => (
    e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>
  ) => {
    // An API message about this field no longer applies once the user edits it.
    if (mutation.error instanceof APIError && mutation.error.field === field) mutation.reset();
    setFormData((prev) => ({
      ...prev,
      [field]: field === 'location' ? e.target.value : Number(e.target.value),
    }));
  };

  if (metadataLoading) {
    return <div className="loading-panel" aria-busy="true">Loading…</div>;
  }

  // An API message about one input shows next to that input (#21).
  const apiError = mutation.error instanceof APIError ? mutation.error : null;
  const fieldError = (field: keyof PredictionRequest) =>
    apiError?.field === field ? apiError.message : null;
  // An API built before #45 sends no location_matched or location_used, so read a missing
  // value from the request instead of reporting every area as unknown.
  const locationMatched = mutation.isSuccess
    ? (mutation.data.location_matched ?? mutation.data.inputs.location !== 'other')
    : false;
  const locationNote =
    mutation.isSuccess && !locationMatched
      ? "The model doesn't know this area, so the estimate uses no specific location."
      : null;
  const describedBy = (field: keyof PredictionRequest) =>
    fieldError(field) ? `${field}-error` : field === 'location' && locationNote ? 'location-note' : undefined;
  const fieldMessage = (field: keyof PredictionRequest) => {
    const message = fieldError(field);
    if (message) return <p id={`${field}-error`} className="field-error" role="alert">{message}</p>;
    if (field === 'location' && locationNote) return <p id="location-note" className="field-note">{locationNote}</p>;
    return null;
  };
  const money = (value: number) =>
    value.toLocaleString(undefined, { maximumFractionDigits: 0 });

  return (
    <div className="prediction-form">
      <h1>Tunisia House Price Predictor</h1>
      
      {/* noValidate: the browser's own checks would stop the submit before these messages show. */}
      <form onSubmit={handleSubmit} noValidate>
        <div className="form-group">
          <label htmlFor="area">Area (m²)</label>
          <input
            id="area"
            type="number"
            min={validationRanges.area.min}
            max={validationRanges.area.max}
            step="0.1"
            value={formData.area}
            onChange={handleChange('area')}
            required
            aria-invalid={fieldError('area') ? true : undefined}
            aria-describedby={describedBy('area')}
          />
          {fieldMessage('area')}
        </div>

        <div className="form-group">
          <label htmlFor="rooms">Rooms</label>
          <input
            id="rooms"
            type="number"
            min={validationRanges.rooms.min}
            max={validationRanges.rooms.max}
            step="1"
            value={formData.rooms}
            onChange={handleChange('rooms')}
            required
            aria-invalid={fieldError('rooms') ? true : undefined}
            aria-describedby={describedBy('rooms')}
          />
          {fieldMessage('rooms')}
        </div>

        <div className="form-group">
          <label htmlFor="bathrooms">Bathrooms</label>
          <input
            id="bathrooms"
            type="number"
            min={validationRanges.bathrooms.min}
            max={validationRanges.bathrooms.max}
            step="1"
            value={formData.bathrooms}
            onChange={handleChange('bathrooms')}
            required
            aria-invalid={fieldError('bathrooms') ? true : undefined}
            aria-describedby={describedBy('bathrooms')}
          />
          {fieldMessage('bathrooms')}
        </div>

        <div className="form-group">
          <label htmlFor="age">Age (years)</label>
          <input
            id="age"
            type="number"
            min={validationRanges.age.min}
            max={validationRanges.age.max}
            step="1"
            value={formData.age}
            onChange={handleChange('age')}
            required
            aria-invalid={fieldError('age') ? true : undefined}
            aria-describedby={describedBy('age')}
          />
          {fieldMessage('age')}
        </div>

        <div className="form-group">
          <label htmlFor="location">Location</label>
          <select
            id="location"
            value={formData.location}
            onChange={handleChange('location')}
            required
            aria-invalid={fieldError('location') ? true : undefined}
            aria-describedby={describedBy('location')}
          >
            <option value="">Select a location...</option>
            {metadata?.supported_locations?.map((loc) => (
              <option key={loc} value={loc}>
                {loc}
              </option>
            ))}
            <option value="other">Other area</option>
          </select>
          {fieldMessage('location')}
        </div>

        {validationError && (
          <div className="error" role="alert">
            <strong>Error:</strong> {validationError}
          </div>
        )}

        <button type="submit" disabled={mutation.isPending}>
          {mutation.isPending ? 'Predicting...' : 'Predict Price'}
        </button>

      </form>

      {mutation.isError && !apiError?.field && (
        <div className="error">
          <strong>Error:</strong> {mutation.error.message}
        </div>
      )}

      {mutation.isSuccess && mutation.data && (
        <section className="result" aria-labelledby="result-heading">
          <h2 id="result-heading">Estimated price</h2>
          <p className="price">
            {mutation.data.currency} {money(mutation.data.predicted_price)}
          </p>
          {mutation.data.price_low != null && mutation.data.price_high != null && (
            <p className="price-range">
              90% range: {mutation.data.currency} {money(mutation.data.price_low)} to{' '}
              {mutation.data.currency} {money(mutation.data.price_high)}
            </p>
          )}
          <div className="inputs-summary">
            <h3>Input Summary</h3>
            <ul>
              <li>Area: {mutation.data.inputs.area} m²</li>
              <li>Rooms: {mutation.data.inputs.rooms}</li>
              <li>Bathrooms: {mutation.data.inputs.bathrooms}</li>
              <li>Age: {mutation.data.inputs.age} years</li>
              <li>
                Location: {locationMatched
                  ? (mutation.data.location_used ?? mutation.data.inputs.location)
                  : 'Other area (estimated without a specific location)'}
              </li>
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
