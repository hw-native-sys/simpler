; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_gate_select_compact_0_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 3456
  %3 = getelementptr float, ptr addrspace(6) %0, i64 6528
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1536
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %65, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %66

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = getelementptr float, ptr addrspace(6) %2, i64 0
  %11 = getelementptr float, ptr addrspace(6) %3, i64 0
  %12 = getelementptr float, ptr addrspace(6) %0, i64 0
  %13 = getelementptr float, ptr addrspace(6) %4, i64 0
  %14 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %9, i32 1)
  %15 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %9, i32 1)
  %16 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F3EEB88A0000000, <256 x i1> %9, i32 1)
  %17 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xBF3BB39A00000000, <256 x i1> %9, i32 1)
  %18 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xBF1660B340000000, <256 x i1> %9, i32 1)
  %19 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F61F51DE0000000, <256 x i1> %9, i32 1)
  %20 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F33321000000000, <256 x i1> %9, i32 1)
  %21 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F746C3DE0000000, <256 x i1> %9, i32 1)
  %22 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F86D2FC40000000, <256 x i1> %9, i32 1)
  %23 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3FA0D470C0000000, <256 x i1> %9, i32 1)
  %24 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3FBDB1DC40000000, <256 x i1> %9, i32 1)
  %25 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3FEAA449A0000000, <256 x i1> %9, i32 1)
  br label %26

26:                                               ; preds = %33, %8
  %27 = phi i16 [ %63, %33 ], [ 0, %8 ]
  %28 = phi ptr addrspace(6) [ %36, %33 ], [ %10, %8 ]
  %29 = phi ptr addrspace(6) [ %39, %33 ], [ %11, %8 ]
  %30 = phi ptr addrspace(6) [ %61, %33 ], [ %12, %8 ]
  %31 = phi ptr addrspace(6) [ %62, %33 ], [ %13, %8 ]
  %32 = icmp slt i16 %27, 24
  br i1 %32, label %33, label %64

33:                                               ; preds = %26
  %34 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %28, i32 256, i32 0, i32 1)
  %35 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 0
  %36 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 1
  %37 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %29, i32 256, i32 0, i32 1)
  %38 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 0
  %39 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 1
  %40 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %35, <256 x i1> %9)
  %41 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %35, <64 x float> %14, <256 x i1> %9)
  %42 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %35, <64 x float> %14, <256 x i1> %9)
  %43 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %40, float -5.000000e-01, <256 x i1> %9)
  %44 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %43, <256 x i1> %9)
  %45 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %44, <64 x float> %44, <256 x i1> %9)
  %46 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %15, <64 x float> %45, <256 x i1> %9)
  %47 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %17, <64 x float> %16, <64 x float> %46, <256 x i1> %9)
  %48 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %18, <64 x float> %47, <64 x float> %46, <256 x i1> %9)
  %49 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %19, <64 x float> %48, <64 x float> %46, <256 x i1> %9)
  %50 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %20, <64 x float> %49, <64 x float> %46, <256 x i1> %9)
  %51 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %21, <64 x float> %50, <64 x float> %46, <256 x i1> %9)
  %52 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %22, <64 x float> %51, <64 x float> %46, <256 x i1> %9)
  %53 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %23, <64 x float> %52, <64 x float> %46, <256 x i1> %9)
  %54 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %24, <64 x float> %53, <64 x float> %46, <256 x i1> %9)
  %55 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %25, <64 x float> %54, <64 x float> %46, <256 x i1> %9)
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %44, <64 x float> %55, <256 x i1> %9)
  %57 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %41, <64 x float> %56, <64 x float> %56, <256 x i1> %9)
  %58 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %57, <256 x i1> %9)
  %59 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %58, <64 x float> %56, <256 x i1> %42)
  %60 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %59, <64 x float> %38, <256 x i1> %9)
  %61 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %59, ptr addrspace(6) %30, i32 256, i32 2, i32 1, <256 x i1> %9)
  %62 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %60, ptr addrspace(6) %31, i32 256, i32 2, i32 1, <256 x i1> %9)
  %63 = add i16 %27, 1
  br label %26

64:                                               ; preds = %26
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %64
  %65 = add i64 %6, 1
  br label %5, !llvm.loop !1

66:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
