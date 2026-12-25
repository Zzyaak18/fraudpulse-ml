CREATE TABLE IF NOT EXISTS events (
 id VARCHAR(96) PRIMARY KEY,
 ts BIGINT NOT NULL,
 customer BIGINT NOT NULL,
 terminal BIGINT NOT NULL,
 amount DOUBLE PRECISION NOT NULL CHECK (amount >= 0),
 y INTEGER CHECK (y IN (0,1)),
 response TEXT
);
CREATE INDEX IF NOT EXISTS customer_time ON events(customer,ts);
CREATE INDEX IF NOT EXISTS terminal_time ON events(terminal,ts);
CREATE INDEX IF NOT EXISTS event_time ON events(ts);

-- Seeded events use the handbook's fixed seven-day lag. For manual batches
-- keep the time we actually learned the outcome, including late arrivals.
CREATE TABLE IF NOT EXISTS label_receipts (
 event_id VARCHAR(96) PRIMARY KEY REFERENCES events(id),
 received_at BIGINT NOT NULL
);
