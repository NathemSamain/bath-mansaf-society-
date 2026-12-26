-- ============================================================
-- news_articles: provider resume index with published_at DESC
-- ============================================================
-- 20261026120000_news_articles_provider created this index with published_at
-- ascending. The hosted database has it as (provider, stock_id, published_at
-- DESC), so recreate it that way to keep a database built from these
-- migrations (the local copy) identical to hosted. It serves the
-- per-provider resume query (latest published_at per ticker).

DROP INDEX IF EXISTS public.idx_news_articles_provider_stock_published;

CREATE INDEX idx_news_articles_provider_stock_published
  ON public.news_articles (provider, stock_id, published_at DESC);
