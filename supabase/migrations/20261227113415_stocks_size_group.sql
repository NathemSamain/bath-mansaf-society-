ALTER TABLE stocks ADD COLUMN IF NOT EXISTS size_group TEXT CHECK (size_group IN ('large','small'));
UPDATE stocks SET size_group = 'large' WHERE size_group IS NULL;
