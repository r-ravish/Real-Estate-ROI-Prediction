// ===== PAGE NAVIGATION =====
function navigateTo(pageId) {
  // Update Nav Links
  document.querySelectorAll('.nav-link').forEach(link => {
    link.classList.remove('active');
  });
  event.target.classList.add('active');

  // Update Pages
  document.querySelectorAll('.page').forEach(page => {
    page.classList.remove('active');
  });
  
  const targetPage = document.getElementById(`page-${pageId}`);
  if(targetPage) {
    targetPage.classList.add('active');
    window.scrollTo({ top: 0, behavior: 'smooth' });
    
    // Re-trigger animations if needed
    if(pageId === 'home') {
      initHomeAnimations();
    } else if(pageId === 'predict') {
      gsap.fromTo("#page-predict .predict-header", {y: 30, opacity: 0}, {y: 0, opacity: 1, duration: 0.8, ease: "power3.out"});
      gsap.fromTo("#page-predict .form-container", {y: 40, opacity: 0}, {y: 0, opacity: 1, duration: 0.8, delay: 0.2, ease: "power3.out"});
    }
  }
}

// ===== INITIALIZE ANIMATIONS =====
function initHomeAnimations() {
  // Reset counters to 0
  const counters = document.querySelectorAll('.counter');
  counters.forEach(counter => {
    counter.innerText = '0';
    const target = +counter.getAttribute('data-target');
    const increment = target / 50; // speed
    
    const updateCounter = () => {
      const c = +counter.innerText;
      if (c < target) {
        counter.innerText = Math.ceil(c + increment);
        setTimeout(updateCounter, 20);
      } else {
        counter.innerText = target + (target === 92 || target === 70 ? '%' : '');
      }
    };
    
    // Start counter when it comes into view (simple timeout for hero stats)
    setTimeout(updateCounter, 800);
  });

  // GSAP ScrollTrigger for Features
  if (typeof gsap !== 'undefined' && typeof ScrollTrigger !== 'undefined') {
    gsap.registerPlugin(ScrollTrigger);
    
    const reveals = document.querySelectorAll('.reveal');
    reveals.forEach(el => {
      gsap.fromTo(el, 
        { y: 50, opacity: 0 },
        {
          y: 0, 
          opacity: 1,
          duration: 0.8,
          ease: "power3.out",
          scrollTrigger: {
            trigger: el,
            start: "top 85%",
            toggleActions: "play none none reverse"
          }
        }
      );
    });
  }
}

// ===== INITIALIZE VENDORS =====
document.addEventListener('DOMContentLoaded', () => {
  // Vanilla Tilt
  if (typeof VanillaTilt !== 'undefined') {
    VanillaTilt.init(document.querySelectorAll("[data-tilt]"), {
      max: 10,
      speed: 400,
      glare: true,
      "max-glare": 0.1,
      scale: 1.02
    });
  }
  
  // Init home animations on load
  initHomeAnimations();
});

// ===== API & DATA HANDLING =====

// Load Locations
fetch('/api/locations')
  .then(r => r.json())
  .then(locs => {
    const sel = document.getElementById('location');
    if (!sel) return;
    locs.forEach(l => {
      const opt = document.createElement('option');
      opt.value = l; 
      opt.textContent = l;
      if (l === 'Whitefield') opt.selected = true;
      sel.appendChild(opt);
    });
  })
  .catch(() => {
    const sel = document.getElementById('location');
    if (sel) {
      const o = document.createElement('option'); 
      o.value = 'Whitefield'; 
      o.textContent = 'Whitefield'; 
      sel.appendChild(o);
    }
  });

// Amenities Toggle
document.querySelectorAll('.checkbox-btn').forEach(btn => {
  btn.addEventListener('click', (e) => {
    if (e.target.tagName === 'INPUT') return;
    const cb = btn.querySelector('input');
    cb.checked = !cb.checked;
    btn.classList.toggle('active', cb.checked);
  });
});

// Form Submission
const form = document.getElementById('predict-form');
if (form) {
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('predict-btn');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="spinner"></span> Analyzing Market Data...';
    btn.disabled = true;

    // Collect amenities
    const amenities = {};
    document.querySelectorAll('.checkbox-btn input').forEach(cb => {
      amenities[cb.name] = cb.checked ? 1 : 0;
    });

    const data = {
      bhk: document.getElementById('bhk').value,
      total_sqft: document.getElementById('total_sqft').value,
      bathrooms: document.getElementById('bathrooms').value,
      balconies: document.getElementById('balconies').value,
      floor_no: document.getElementById('floor_no').value,
      total_floors: document.getElementById('total_floors').value,
      property_age_yrs: document.getElementById('property_age_yrs').value,
      parking_count: document.getElementById('parking_count').value,
      location: document.getElementById('location').value,
      property_type: document.getElementById('property_type').value,
      furnishing: document.getElementById('furnishing').value,
      rera_registered: document.getElementById('rera_registered').value,
      availability: document.getElementById('availability').value,
      price_per_sqft: document.getElementById('price_per_sqft').value,
      amenities: amenities,
    };

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST', 
        headers: { 'Content-Type': 'application/json' }, 
        body: JSON.stringify(data)
      });
      const result = await resp.json();

      if (result.success) {
        const p = result.predictions;
        const loc = result.location_info;
        
        // Animate numbers if possible, otherwise just set text
        document.getElementById('result-price').textContent = p.price_formatted;
        document.getElementById('result-rent').textContent = p.monthly_rent_formatted;
        document.getElementById('result-rps').textContent = `Rent/Sqft: ₹${p.rent_per_sqft}/mo`;
        document.getElementById('result-roi').textContent = p.annual_roi + '%';

        document.getElementById('result-details').innerHTML = `
          <div style="margin-bottom:0.5rem"><strong style="color:white">Location Insight:</strong> ${loc.name} is classified as a ${loc.tier_label} market.</div>
          <div style="margin-bottom:1rem"><strong style="color:white">Proximity:</strong> Metro (${loc.dist_metro} km), IT Park (${loc.dist_it_park} km), CBD (${loc.dist_cbd} km)</div>
          <div style="color:var(--accent-1); font-size:0.85rem">
            [Model Telemetry] Price: ${result.model_info.price_approach} (R²=${result.model_info.price_r2}) • Rent: XGBoost RPS (R²=${result.model_info.rps_r2})
          </div>
        `;

        const resSection = document.getElementById('results-section');
        resSection.style.display = 'block';
        
        // Animate results container
        gsap.fromTo(resSection, 
          {y: 40, opacity: 0}, 
          {y: 0, opacity: 1, duration: 0.8, ease: "power3.out"}
        );

        resSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } else {
        alert('Prediction error: ' + result.error);
      }
    } catch (err) {
      alert('Server error: ' + err.message);
    } finally {
      btn.innerHTML = originalText;
      btn.disabled = false;
    }
  });
}
