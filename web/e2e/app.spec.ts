import { expect, test, type Page } from "@playwright/test";

// Runs against the demo catalogue from scripts/seed_demo.py (invented titles in
// three groups: "... Adventure Quest", "... Racing", PC accessories).

async function search(page: Page, q: string) {
  await page.getByTestId("search-input").fill(q);
  await page.getByTestId("search-submit").click();
}

test("the landing page shows the measured results and leads to the demo", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("evaluated on Amazon reviews");
  await expect(page.getByTestId("leaderboard").locator("li")).toHaveCount(5);
  await page.getByTestId("cta-demo").click();
  await expect(page).toHaveURL(/\/search$/);
});

test("visitors see trending games", async ({ page }) => {
  await page.goto("/search");
  await expect(page.getByTestId("recs-heading")).toHaveText("Trending now");
  const cards = page.getByTestId("recs").getByTestId("item-card");
  await expect(cards).toHaveCount(10);
  await expect(cards.first().getByTestId("stars")).toBeVisible();   // Amazon star rating on every card
  // games and hardware are separate lists
  for (const t of await cards.locator(".item-title").allTextContents()) expect(t).toMatch(/Adventure Quest|Racing/);
  await page.getByTestId("tab-hardware").click();
  await expect(cards.first()).toContainText(/Keyboard|Mouse|Headset|Dock|Wheel|Pad|Stick|Controller/);
  for (const t of await cards.locator(".item-title").allTextContents()) expect(t).not.toMatch(/Adventure Quest|Racing$/);
});

test("search by meaning, narrowed by filters, and filters without a query", async ({ page }) => {
  await page.goto("/search");
  await search(page, "fast cars");                          // no title contains these words
  const titles = page.getByTestId("search-results").getByTestId("item-card").locator(".item-title");
  await expect(titles.first()).toBeVisible();
  expect((await titles.allTextContents()).slice(0, 3).some((t) => /Racing/.test(t))).toBeTruthy();

  // the same query within one platform: only that platform's products
  await page.getByTestId("filter-system").selectOption("PlayStation 5");
  await expect(titles.first()).toContainText("Adventure Quest");
  for (const t of await titles.allTextContents()) expect(t).toContain("Adventure Quest");

  // filters alone: accessories rated 4.5 stars and up
  await page.getByTestId("filters-clear").click();
  await page.getByTestId("filter-kind").selectOption("accessory");
  await page.getByTestId("filter-rating").selectOption("4.5");
  await expect(titles.first()).toBeVisible();
  for (const t of await titles.allTextContents()) expect(t).not.toMatch(/Adventure Quest|Racing$/);
  for (const s of await page.getByTestId("search-results").getByTestId("stars").allTextContents())
    expect(parseFloat(s.replace("★", ""))).toBeGreaterThanOrEqual(4.5);

  await titles.first().click();
  await expect(page.getByTestId("item-title")).toBeVisible();
  await expect(page.getByTestId("similar").getByTestId("item-card").first()).toBeVisible();
});

test(t))).toBeTruthy();

  await top3.first().click();
  await expect(page.getByTestId("item-title")).toHaveText(titles[0]);
  await expect(page.getByTestId("similar").getByTestId("item-card").first()).toBeVisible();
});

test("sign up, save a game, get recommendations from the wishlist", async ({ page }) => {
  await page.goto("/wishlist");
  await expect(page).toHaveURL(/\/login\?next=%2Fwishlist|\/login\?next=\/wishlist/);  // signed-out users are sent to sign in

  await page.getByTestId("auth-switch").click();
  await page.getByTestId("email").fill(`e2e-${Date.now()}@example.com`);
  await page.getByTestId("password").fill("correct-horse-1");
  await page.getByTestId("auth-submit").click();
  await expect(page).toHaveURL(/\/wishlist$/);
  await expect(page.getByTestId("empty")).toBeVisible();
  await expect(page.getByTestId("recs-heading")).toHaveText("Trending now");

  await page.goto("/item/demo-adv-0");
  await expect(page.getByTestId("item-title")).toHaveText("Sky Ruins Adventure Quest");
  await expect(page.getByTestId("stars").first()).toContainText("ratings on Amazon (2023)");
  await expect(page.getByTestId("similar").getByTestId("stars").first()).toBeVisible();
  // product details: listing facts, review numbers from the data, listing text
  await expect(page.getByTestId("facts")).toContainText("Released");
  await expect(page.getByTestId("facts")).toContainText("ESRB rating");
  await expect(page.getByTestId("facts")).toContainText(/Reviews in this data\s*\d+, average/);
  await expect(page.getByTestId("about")).toContainText("invented product in the demo catalogue");
  await page.getByTestId("wishlist-toggle").click();
  await expect(page.getByTestId("wishlist-toggle")).toHaveText(/In your wishlist/);

  await page.getByTestId("nav-wishlist").click();
  await expect(page.getByTestId("wishlist")).toContainText("Sky Ruins Adventure Quest");
  await expect(page.getByTestId("recs-heading")).toHaveText(/Based on your wishlist/);
  // neighbours of an adventure game are the other adventure games
  const firstRec = page.getByTestId("recs").getByTestId("item-card").first();
  await expect(firstRec).toContainText("Adventure Quest");
  await expect(firstRec.getByTestId("because")).toHaveText("Because you saved Sky Ruins Adventure Quest");

  await page.getByTestId("wishlist-remove").click();
  await expect(page.getByTestId("empty")).toBeVisible();
});

test("a wrong password shows an error and keeps the visitor signed out", async ({ page }) => {
  await page.goto("/login");
  await page.getByTestId("email").fill("nobody@example.com");
  await page.getByTestId("password").fill("wrong-password");
  await page.getByTestId("auth-submit").click();
  await expect(page.getByTestId("auth-error")).toHaveText("wrong email or password");
  await expect(page.getByTestId("nav-login")).toBeVisible();
});
