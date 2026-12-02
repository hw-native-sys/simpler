; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf__c2a_compress__2_1(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 512
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %62, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %63

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %8 = getelementptr float, ptr addrspace(6) %0, i64 0
  %9 = getelementptr float, ptr addrspace(6) %0, i64 256
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %7, i32 1)
  br label %12

12:                                               ; preds = %18, %6
  %13 = phi i16 [ %35, %18 ], [ 0, %6 ]
  %14 = phi <64 x float> [ %34, %18 ], [ %11, %6 ]
  %15 = phi ptr addrspace(6) [ %21, %18 ], [ %8, %6 ]
  %16 = phi ptr addrspace(6) [ %24, %18 ], [ %9, %6 ]
  %17 = icmp slt i16 %13, 4
  br i1 %17, label %18, label %36

18:                                               ; preds = %12
  %19 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %15, i32 256, i32 0, i32 1)
  %20 = extractvalue { <64 x float>, ptr addrspace(6) } %19, 0
  %21 = extractvalue { <64 x float>, ptr addrspace(6) } %19, 1
  %22 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %16, i32 256, i32 0, i32 1)
  %23 = extractvalue { <64 x float>, ptr addrspace(6) } %22, 0
  %24 = extractvalue { <64 x float>, ptr addrspace(6) } %22, 1
  %25 = sext i16 %13 to i64
  %26 = trunc i64 %25 to i32
  %27 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %26, <256 x i1> %7, i32 1)
  %28 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %20, <256 x i1> %7)
  %29 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %23, <64 x float> %23, <256 x i1> %7)
  %30 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %10, <64 x i32> %27, <256 x i1> %7)
  %31 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %28, <64 x float> %29, <256 x i1> %7)
  %32 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %31, <256 x i1> %7)
  %33 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %32, <256 x i1> %7, i32 1)
  %34 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %33, <64 x float> %14, <256 x i1> %30)
  %35 = add i16 %13, 1
  br label %12

36:                                               ; preds = %12
  %37 = call <256 x i1> @llvm.hivm.pset.b32(i32 4)
  %38 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %7, i32 1)
  %39 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.500000e+00, <256 x i1> %7, i32 1)
  %40 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e-01, <256 x i1> %7, i32 1)
  %41 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2139095040, <256 x i1> %7, i32 1)
  %42 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %14, <256 x i1> %37)
  %43 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %42, <256 x i1> %7, i32 1)
  %44 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %43, float 0x3F60000000000000, <256 x i1> %7)
  %45 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %44, float 0x3EB0C6F7A0000000, <256 x i1> %7)
  %46 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %38, <64 x float> %45, <256 x i1> %7)
  %47 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %45, float -5.000000e-01, <256 x i1> %7)
  %48 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %45, float -1.000000e+00, <256 x i1> %7)
  %49 = bitcast <64 x float> %45 to <64 x i32>
  %50 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %49, <64 x i32> %41, <256 x i1> %7)
  %51 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %46, <256 x i1> %7)
  %52 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %38, <64 x float> %48, <64 x float> %46, <256 x i1> %7)
  %53 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %47, <64 x float> %51, <256 x i1> %7)
  %54 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %39, <64 x float> %53, <64 x float> %51, <256 x i1> %7)
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %54, <256 x i1> %7)
  %56 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %55, float -1.000000e+00, <256 x i1> %7)
  %57 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %46, <64 x float> %56, <64 x float> %55, <256 x i1> %7)
  %58 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %52, <64 x float> %45, <64 x float> %57, <256 x i1> %7)
  %59 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %58, <64 x float> %55, <256 x i1> %7)
  %60 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %55, <64 x float> %59, <64 x float> %40, <256 x i1> %7)
  %61 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %11, <64 x float> %60, <256 x i1> %50)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %61, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %7)
  call void @llvm.hivm.mem.bar.vst.vld()
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %36
  %62 = add i64 %4, 1
  br label %3, !llvm.loop !1

63:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
